import os
from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import CFG

class TerraSegDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transforms: A.Compose, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read image: {row['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.is_train:
            mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f"Failed to read mask: {row['mask_path']}")
            mask = np.isin(mask, CFG.foreground_values).astype(np.float32)
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].float()
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            return image, mask

        h, w = image.shape[:2]
        augmented = self.transforms(image=image)
        image = augmented["image"]
        return image, row["id"], h, w

def resolve_mask_path(image_path: str) -> str:
    image_name = Path(image_path).stem
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        candidate = os.path.join(CFG.TRAIN_MASK_DIR, image_name + ext)
        if os.path.exists(candidate):
            return candidate

    candidate = image_path.replace("train_images", "train_masks")
    if os.path.exists(candidate):
        return candidate
    return None

def compute_mask_coverage(mask_path: str) -> float:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return 0.0
    fg = np.isin(mask, CFG.foreground_values).astype(np.float32)
    return float(fg.mean())

def prepare_train_df() -> pd.DataFrame:
    from utils import list_images
    image_paths = list_images(CFG.TRAIN_IMG_DIR)
    if len(image_paths) == 0:
        return pd.DataFrame(columns=["id", "image_path", "mask_path", "coverage"])

    df = pd.DataFrame({"image_path": image_paths})
    df["id"] = df["image_path"].map(lambda p: Path(p).stem)
    df["mask_path"] = df["image_path"].map(resolve_mask_path)
    df = df[df["mask_path"].notna()].reset_index(drop=True)

    tqdm.pandas(desc="Coverage")
    df["coverage"] = df["mask_path"].progress_apply(compute_mask_coverage)
    return df

def prepare_test_df() -> pd.DataFrame:
    from utils import list_images
    test_images = list_images(CFG.TEST_IMG_DIR)
    if len(test_images) == 0:
        return pd.DataFrame(columns=["id", "image_path"])
    test_df = pd.DataFrame({"image_path": test_images})
    test_df["id"] = test_df["image_path"].map(lambda p: Path(p).stem)
    return test_df

def add_folds(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fold"] = -1
    n_splits = min(CFG.n_fold, len(df))
    if n_splits < 2:
        if len(df) < 2:
            df["fold"] = 0
            return df

        val_ratio = float(np.clip(CFG.single_fold_valid_ratio, 0.05, 0.5))
        val_count = int(round(len(df) * val_ratio))
        val_count = min(max(val_count, 1), len(df) - 1)

        val_idx = None
        if df["coverage"].nunique() > 1:
            coverage_bins = pd.qcut(df["coverage"], q=min(5, len(df)), labels=False, duplicates="drop")
            if coverage_bins.nunique() > 1:
                _, val_indices = train_test_split(
                    df.index.values,
                    test_size=val_count,
                    random_state=CFG.seed,
                    stratify=coverage_bins,
                )
                val_idx = val_indices

        if val_idx is None:
            val_idx = df.sample(n=val_count, random_state=CFG.seed).index.values

        df.loc[val_idx, "fold"] = 0
        return df

    can_stratify = df["coverage"].nunique() > 1 and len(df) >= n_splits
    if can_stratify:
        n_bins = min(10, max(2, len(df) // n_splits))
        df["coverage_bin"] = pd.qcut(df["coverage"], q=n_bins, labels=False, duplicates="drop")
        if df["coverage_bin"].nunique() >= n_splits:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=CFG.seed)
            for fold, (_, val_idx) in enumerate(splitter.split(df, df["coverage_bin"])):
                df.loc[val_idx, "fold"] = fold
            return df

    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=CFG.seed)
    for fold, (_, val_idx) in enumerate(splitter.split(df)):
        df.loc[val_idx, "fold"] = fold
    return df

def make_elastic_transform() -> A.BasicTransform:
    try:
        return A.ElasticTransform(alpha=1.0, sigma=40, alpha_affine=40, p=1.0)
    except TypeError:
        return A.ElasticTransform(alpha=1.0, sigma=40, p=1.0)

def make_coarse_dropout() -> A.BasicTransform:
    max_h = max(8, CFG.img_size[0] // 12)
    max_w = max(8, CFG.img_size[1] // 12)
    try:
        return A.CoarseDropout(
            max_holes=8,
            max_height=max_h,
            max_width=max_w,
            min_holes=2,
            fill_value=0,
            mask_fill_value=0,
            p=0.25,
        )
    except TypeError:
        return A.CoarseDropout(
            num_holes_range=(2, 8),
            hole_height_range=(8, max_h),
            hole_width_range=(8, max_w),
            fill=0,
            fill_mask=0,
            p=0.25,
        )

def build_transforms() -> dict:
    train_tfms = A.Compose(
        [
            A.Resize(CFG.img_size[0], CFG.img_size[1], interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.08,
                scale_limit=0.20,
                rotate_limit=40,
                border_mode=cv2.BORDER_REFLECT_101,
                interpolation=cv2.INTER_LINEAR,
                p=0.6,
            ),
            A.OneOf(
                [
                    A.GridDistortion(num_steps=5, distort_limit=0.10, p=1.0),
                    make_elastic_transform(),
                ],
                p=0.25,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.30, contrast_limit=0.30, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=20, val_shift_limit=15, p=1.0),
                    A.CLAHE(clip_limit=4.0, p=1.0),
                    A.RandomGamma(gamma_limit=(70, 130), p=1.0),
                ],
                p=0.85,
            ),
            A.OneOf(
                [
                    A.GaussNoise(p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),
                ],
                p=0.25,
            ),
            make_coarse_dropout(),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0),
            ToTensorV2(),
        ],
        p=1.0,
    )

    valid_tfms = A.Compose(
        [
            A.Resize(CFG.img_size[0], CFG.img_size[1], interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=255.0),
            ToTensorV2(),
        ],
        p=1.0,
    )
    return {"train": train_tfms, "valid": valid_tfms}
