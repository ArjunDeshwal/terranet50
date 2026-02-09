import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from config import CFG

def build_model(model_name: str, encoder_name: str) -> nn.Module:
    if not hasattr(smp, model_name):
        raise ValueError(f"smp has no model '{model_name}' in this environment.")

    model_cls = getattr(smp, model_name)
    kwargs = dict(
        encoder_name=encoder_name,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    )
    if model_name == "DeepLabV3Plus":
        kwargs["encoder_output_stride"] = 16

    model = model_cls(**kwargs)
    return model.to(CFG.device)

class IoUCentricLoss(nn.Module):
    def __init__(self, pos_weight: float):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.tversky = smp.losses.TverskyLoss(mode="binary", from_logits=True, alpha=0.3, beta=0.7)
        self.lovasz = None
        if hasattr(smp.losses, "LovaszLoss"):
            self.lovasz = smp.losses.LovaszLoss(mode="binary", from_logits=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight.to(logits.device))
        dice = self.dice(logits, targets)
        tversky = self.tversky(logits, targets)

        if self.lovasz is not None:
            lovasz = self.lovasz(logits, targets)
            return 0.25 * bce + 0.30 * dice + 0.20 * tversky + 0.25 * lovasz
        return 0.35 * bce + 0.40 * dice + 0.25 * tversky

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_state = model.state_dict()
        for k, ema_v in self.module.state_dict().items():
            model_v = model_state[k].detach()
            if not torch.is_floating_point(ema_v):
                ema_v.copy_(model_v)
            else:
                ema_v.mul_(self.decay).add_(model_v, alpha=1.0 - self.decay)

def batch_iou_from_logits(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = (preds + targets - preds * targets).sum(dim=(1, 2, 3))
    iou = ((inter + 1e-7) / (union + 1e-7)).mean()
    return float(iou.item())
