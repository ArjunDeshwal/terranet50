import os
import time
import math
import gc
import torch
import torch.optim as optim
from torch.cuda import amp
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from config import CFG, ModelVariant
from utils import save_checkpoint, load_checkpoint
from dataset import TerraSegDataset, make_loader, build_transforms, prepare_train_df, add_folds
from model import build_model, IoUCentricLoss, ModelEMA, batch_iou_from_logits

def train_one_epoch(
    model: torch.nn.Module,
    ema: ModelEMA,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    scaler: amp.GradScaler,
    epoch: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss = 0.0
    seen = 0
    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Train E{epoch}")
    for step, (images, masks) in pbar:
        images = images.to(CFG.device, dtype=torch.float, non_blocking=True)
        masks = masks.to(CFG.device, dtype=torch.float, non_blocking=True)
        bsz = images.size(0)

        with amp.autocast(enabled=CFG.use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
            loss_for_step = loss / CFG.grad_accum_steps

        scaler.scale(loss_for_step).backward()

        should_step = ((step + 1) % CFG.grad_accum_steps == 0) or ((step + 1) == len(loader))
        if should_step:
            if CFG.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.max_grad_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            if scheduler is not None:
                scheduler.step()

        running_loss += loss.item() * bsz
        seen += bsz
        pbar.set_postfix(loss=f"{running_loss / max(seen, 1):.4f}", lr=optimizer.param_groups[0]["lr"])

    return running_loss / max(seen, 1)

@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    threshold: float = 0.5,
) -> tuple:
    model.eval()
    running_loss = 0.0
    running_iou = 0.0
    seen = 0

    pbar = tqdm(loader, total=len(loader), desc="Valid")
    for images, masks in pbar:
        images = images.to(CFG.device, dtype=torch.float, non_blocking=True)
        masks = masks.to(CFG.device, dtype=torch.float, non_blocking=True)
        bsz = images.size(0)

        logits = model(images)
        loss = criterion(logits, masks)
        iou = batch_iou_from_logits(logits, masks, threshold=threshold)

        running_loss += loss.item() * bsz
        running_iou += iou * bsz
        seen += bsz
        pbar.set_postfix(loss=f"{running_loss / seen:.4f}", iou=f"{running_iou / seen:.4f}")

    return running_loss / max(seen, 1), running_iou / max(seen, 1)

@torch.no_grad()
def optimize_threshold(model: torch.nn.Module, loader: DataLoader, thresholds: list) -> tuple:
    model.eval()
    intersections = np.zeros(len(thresholds), dtype=np.float64)
    unions = np.zeros(len(thresholds), dtype=np.float64)

    pbar = tqdm(loader, total=len(loader), desc="Threshold search")
    for images, masks in pbar:
        images = images.to(CFG.device, dtype=torch.float, non_blocking=True)
        probs = torch.sigmoid(model(images)).cpu().numpy()
        gts = (masks.numpy() > 0.5)

        for i, thr in enumerate(thresholds):
            preds = probs > thr
            intersections[i] += np.logical_and(preds, gts).sum()
            unions[i] += np.logical_or(preds, gts).sum()

    ious = (intersections + 1e-7) / (unions + 1e-7)
    best_idx = int(np.argmax(ious))
    return float(thresholds[best_idx]), float(ious[best_idx])

def train_single_fold(
    df: torch.pd.DataFrame,
    fold: int,
    variant: ModelVariant,
    transforms: dict,
) -> str:
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    valid_df = df[df["fold"] == fold].reset_index(drop=True)

    if CFG.debug:
        train_df = train_df.head(64).copy()
        valid_df = valid_df.head(32).copy()

    train_ds = TerraSegDataset(train_df, transforms["train"], is_train=True)
    valid_ds = TerraSegDataset(valid_df, transforms["valid"], is_train=True)
    train_loader = make_loader(train_ds, CFG.train_batch_size, shuffle=True)
    valid_loader = make_loader(valid_ds, CFG.valid_batch_size, shuffle=False)

    pos_ratio = float(train_df["coverage"].mean()) if len(train_df) else 0.1
    pos_weight = float(np.clip((1.0 - pos_ratio) / max(pos_ratio, 1e-4), 1.0, 20.0))

    print(f"Fold {fold} | {variant.model_name}/{variant.encoder_name} | train={len(train_df)} valid={len(valid_df)}")

    try:
        model = build_model(variant.model_name, variant.encoder_name)
    except Exception as e:
        print(f"Skipping variant {variant.tag} due to failure: {e}")
        return None

    ema = ModelEMA(model, decay=CFG.ema_decay)
    criterion = IoUCentricLoss(pos_weight=pos_weight).to(CFG.device)
    optimizer = optim.AdamW(model.parameters(), lr=CFG.learning_rate, weight_decay=CFG.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / CFG.grad_accum_steps))
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=CFG.learning_rate, total_steps=steps_per_epoch * CFG.epochs, pct_start=0.1
    )
    scaler = amp.GradScaler(enabled=CFG.use_amp)

    ckpt_path = os.path.join(CFG.ckpt_dir, f"{variant.tag}_fold{fold}_best.pth")
    best_iou, stale_epochs = -1.0, 0

    for epoch in range(1, CFG.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, ema, train_loader, criterion, optimizer, scheduler, scaler, epoch)
        val_loss, val_iou = validate(ema.module, valid_loader, criterion, threshold=0.5)
        
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_iou={val_iou:.4f} | {time.time()-start:.1f}s")

        if val_iou > best_iou:
            best_iou, stale_epochs = val_iou, 0
            payload = {
                "model_name": variant.model_name, "encoder_name": variant.encoder_name,
                "fold": fold, "state_dict": ema.module.state_dict(),
                "best_iou": best_iou, "best_threshold": 0.5, "weight": variant.weight,
                "img_size": CFG.img_size,
            }
            save_checkpoint(ckpt_path, payload)
        else:
            stale_epochs += 1

        if stale_epochs >= CFG.early_stopping_patience:
            break

    if os.path.exists(ckpt_path):
        payload = load_checkpoint(ckpt_path)
        model.load_state_dict(payload["state_dict"])
        best_thr, _ = optimize_threshold(model, valid_loader, CFG.threshold_grid)
        payload["best_threshold"] = best_thr
        save_checkpoint(ckpt_path, payload)

    del model, ema, optimizer, scheduler, scaler
    torch.cuda.empty_cache()
    gc.collect()
    return ckpt_path

def run_training():
    df = prepare_train_df()
    if len(df) < 2: return []
    df = add_folds(df)
    transforms = build_transforms()

    ckpts = []
    from config import safe_name
    for v in CFG.model_variants:
        variant = ModelVariant(v["model_name"], v["encoder_name"], v.get("weight", 1.0))
        fold_ids = sorted([int(x) for x in df["fold"].unique() if x >= 0])
        for fold in fold_ids:
            ckpt = train_single_fold(df, fold, variant, transforms)
            if ckpt: ckpts.append(ckpt)
    return ckpts
