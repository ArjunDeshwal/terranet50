import os
import cv2
import glob
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Optional

from config import CFG
from utils import load_checkpoint, rle_encode, refine_mask
from dataset import TerraSegDataset, make_loader, build_transforms, prepare_test_df
from model import build_model

def resize_for_scale(images: torch.Tensor, scale: float) -> torch.Tensor:
    if abs(scale - 1.0) < 1e-8:
        return images
    h, w = images.shape[-2:]
    target_h = max(32, int(round((h * scale) / 32.0) * 32))
    target_w = max(32, int(round((w * scale) / 32.0) * 32))
    return F.interpolate(images, size=(target_h, target_w), mode="bilinear", align_corners=False)

def apply_flip(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "h": return torch.flip(x, dims=[3])
    if mode == "v": return torch.flip(x, dims=[2])
    if mode == "hv": return torch.flip(x, dims=[2, 3])
    return x

def undo_flip(x: torch.Tensor, mode: str) -> torch.Tensor:
    return apply_flip(x, mode)

@torch.no_grad()
def predict_with_tta(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    base_hw = images.shape[-2:]
    scales = CFG.tta_scales if CFG.use_tta else (1.0,)
    flips = ("none", "h", "v", "hv") if CFG.use_tta else ("none",)

    probs_sum, count = None, 0
    for scale in scales:
        scaled = resize_for_scale(images, scale)
        for flip_mode in flips:
            aug = apply_flip(scaled, flip_mode)
            logits = model(aug)
            logits = undo_flip(logits, flip_mode)
            if logits.shape[-2:] != base_hw:
                logits = F.interpolate(logits, size=base_hw, mode="bilinear", align_corners=False)
            probs = torch.sigmoid(logits)
            probs_sum = probs if probs_sum is None else probs_sum + probs
            count += 1
    return probs_sum / max(count, 1)

def discover_checkpoints() -> List[str]:
    ckpts = sorted(glob.glob(os.path.join(CFG.ckpt_dir, "*.pth")))
    if not ckpts: ckpts = sorted(glob.glob("*.pth"))
    return ckpts

def load_ensemble() -> List[Dict]:
    ensemble = []
    for path in discover_checkpoints():
        try:
            payload = load_checkpoint(path)
            model = build_model(payload["model_name"], payload["encoder_name"])
            model.load_state_dict(payload["state_dict"])
            model.eval()
            ensemble.append({
                "model": model, "threshold": payload.get("best_threshold", 0.5),
                "weight": payload.get("weight", 1.0)
            })
        except Exception as e:
            print(f"Failed to load {path}: {e}")
    return ensemble

def run_inference():
    test_df = prepare_test_df()
    if len(test_df) == 0: return

    transforms = build_transforms()
    test_ds = TerraSegDataset(test_df, transforms["valid"], is_train=False)
    test_loader = make_loader(test_ds, CFG.valid_batch_size, shuffle=False)

    ensemble = load_ensemble()
    if not ensemble: return

    avg_threshold = float(np.mean([m["threshold"] for m in ensemble]))
    submission_rows = []
    for images, ids, hs, ws in tqdm(test_loader, desc="Inference"):
        images = images.to(CFG.device, dtype=torch.float)
        weighted_prob_sum, weight_sum, hard_vote_sum = None, 0.0, None
        
        for item in ensemble:
            probs = predict_with_tta(item["model"], images)
            weighted_prob_sum = probs * item["weight"] if weighted_prob_sum is None else weighted_prob_sum + probs * item["weight"]
            weight_sum += item["weight"]
            hard = (probs > item["threshold"]).float()
            hard_vote_sum = hard if hard_vote_sum is None else hard_vote_sum + hard

        avg_probs = weighted_prob_sum / weight_sum
        soft_mask = (avg_probs > avg_threshold).float()
        vote_mask = (hard_vote_sum / len(ensemble) > CFG.ensemble_vote_threshold).float()
        preds = ((soft_mask + vote_mask) >= 1.0).float().cpu().numpy()

        for i, image_id in enumerate(ids):
            pred_mask = preds[i, 0].astype(np.uint8)
            h, w = int(hs[i]), int(ws[i])
            if pred_mask.shape != (h, w):
                pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            submission_rows.append([image_id, rle_encode(refine_mask(pred_mask))])

    pd.DataFrame(submission_rows, columns=["image_id", "encoded_pixels"]).to_csv(CFG.submission_path, index=False)
