import os
import re
from dataclasses import dataclass
from typing import List, Dict
import torch
import numpy as np

class CFG:
    seed = 42
    debug = False
    exp_name = "terraseg_beast_iou"

    # Training setup
    img_size = (512, 512)
    epochs = 20
    n_fold = 1
    single_fold_valid_ratio = 0.15
    train_batch_size = 8
    valid_batch_size = 12
    grad_accum_steps = 2
    num_workers = 2
    learning_rate = 2e-4
    min_lr = 1e-6
    weight_decay = 1e-4
    max_grad_norm = 1.0
    early_stopping_patience = 6
    ema_decay = 0.999

    # Inference setup
    use_tta = True
    tta_scales = (1.0, 1.25)
    threshold_grid = np.round(np.arange(0.20, 0.81, 0.01), 2).tolist()
    postprocess = True
    min_component_size = 40
    ensemble_vote_threshold = 0.5

    # Labels
    foreground_values = (27, 39)

    # Model candidates (best-first)
    model_variants = [
        {"model_name": "Segformer", "encoder_name": "mit_b5", "weight": 1.2},
        {"model_name": "DeepLabV3Plus", "encoder_name": "mit_b5", "weight": 1.0},
        {"model_name": "UnetPlusPlus", "encoder_name": "resnext101_32x8d", "weight": 0.9},
    ]

    # Paths
    data_root = os.getenv(
        "TERRASEG_DATA_ROOT",
        "./terra-seg-rugged-terrain-segmentation/offroad-seg-kaggle",
    )
    TRAIN_IMG_DIR = os.getenv("TERRASEG_TRAIN_IMG_DIR", os.path.join(data_root, "train_images"))
    TRAIN_MASK_DIR = os.getenv("TERRASEG_TRAIN_MASK_DIR", os.path.join(data_root, "train_masks"))
    TEST_IMG_DIR = os.getenv("TERRASEG_TEST_IMG_DIR", os.path.join(data_root, "test_images_padded"))

    output_root = os.getenv("TERRASEG_OUTPUT_DIR", "./outputs")
    ckpt_dir = os.path.join(output_root, "checkpoints")
    submission_path = os.path.join(output_root, "submission.csv")

    mode = os.getenv("TERRASEG_MODE", "train_and_infer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

@dataclass
class ModelVariant:
    model_name: str
    encoder_name: str
    weight: float = 1.0

    @property
    def tag(self) -> str:
        return f"{safe_name(self.model_name)}_{safe_name(self.encoder_name)}"

def safe_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text)
