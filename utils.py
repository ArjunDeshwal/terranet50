import os
import random
import glob
import cv2
import torch
import numpy as np
from config import CFG

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def ensure_dirs() -> None:
    os.makedirs(CFG.output_root, exist_ok=True)
    os.makedirs(CFG.ckpt_dir, exist_ok=True)

def list_images(folder: str) -> list:
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(folder, p)))
    return sorted(files)

def rle_encode(mask: np.ndarray) -> str:
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)

def refine_mask(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(np.uint8)
    if not CFG.postprocess:
        return mask

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    if CFG.min_component_size > 1:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        clean = np.zeros_like(mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= CFG.min_component_size:
                clean[labels == i] = 1
        mask = clean
    return mask

def save_checkpoint(path: str, payload: dict) -> None:
    torch.save(payload, path)

def load_checkpoint(path: str) -> dict:
    return torch.load(path, map_location=CFG.device)
