"""
src/dataset.py
══════════════════════════════════════════════════════════════
Custom PyTorch Dataset for APTOS 2019 Diabetic Retinopathy.

Key preprocessing steps:
  1. Black-border crop  — removes uninformative dark edges around
     the retinal image using a threshold-based mask.
  2. Resize to (IMAGE_SIZE × IMAGE_SIZE).
  3. Albumentations augmentation pipeline (train) or plain
     normalization (val/test).
══════════════════════════════════════════════════════════════
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ──────────────────────────────────────────────────────────────
#  Preprocessing helpers
# ──────────────────────────────────────────────────────────────

def crop_black_borders(image: np.ndarray, tolerance: int = 7) -> np.ndarray:
    """
    Remove the dark/black borders that surround fundus photographs.

    Parameters
    ----------
    image     : H×W×C uint8 numpy array (BGR or RGB — order doesn't matter).
    tolerance : pixel brightness threshold below which a pixel is
                considered "black background".

    Returns
    -------
    Cropped image (may be the same size if no black borders detected).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Binary mask: True where the image is NOT black background
    mask = gray > tolerance

    # Find the bounding box of the non-black region
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any() or not cols.any():
        # Completely black → return as-is to avoid empty array
        return image

    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]

    return image[row_min: row_max + 1, col_min: col_max + 1]


def load_and_preprocess(image_path: str, image_size: int = 224) -> np.ndarray:
    """
    Read an image from disk, crop black borders, resize, convert to RGB.

    Returns
    -------
    np.ndarray of shape (image_size, image_size, 3), dtype=uint8, RGB.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {image_path}")

    img = crop_black_borders(img)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LANCZOS4)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


# ──────────────────────────────────────────────────────────────
#  Albumentations pipelines
# ──────────────────────────────────────────────────────────────

# ImageNet normalization (used for pretrained backbones)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = 224) -> A.Compose:
    """Heavy augmentation pipeline for the training split."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=0.05, scale=(0.9, 1.1),
                 rotate=(-30, 30), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2,
                                   contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10,
                             sat_shift_limit=20,
                             val_shift_limit=10, p=0.3),
        A.GaussNoise(std_range=(0.04, 0.2), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.CoarseDropout(
            num_holes_range=(4, 8),
            hole_height_range=(image_size // 10, image_size // 10),
            hole_width_range=(image_size // 10, image_size // 10),
            p=0.2
        ),
        A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 224) -> A.Compose:
    """Minimal pipeline for validation / inference."""
    return A.Compose([
        A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ToTensorV2(),
    ])


# ──────────────────────────────────────────────────────────────
#  Dataset class
# ──────────────────────────────────────────────────────────────

class RetinopathyDataset(Dataset):
    """
    PyTorch Dataset for APTOS 2019 Diabetic Retinopathy Detection.

    Expected CSV columns:
        id_code   — image filename stem (without extension)
        diagnosis — integer label 0–4

    Parameters
    ----------
    csv_path   : path to train.csv (or None for test-only mode).
    image_dir  : directory containing the .png images.
    image_size : spatial resolution after resize.
    transform  : albumentations Compose pipeline.
    is_test    : if True, __getitem__ returns (tensor, image_id) instead
                 of (tensor, label).
    """

    CLASS_NAMES = {
        0: "No DR",
        1: "Mild",
        2: "Moderate",
        3: "Severe",
        4: "Proliferative DR",
    }

    def __init__(
        self,
        csv_path: Optional[str],
        image_dir: str,
        image_size: int = 224,
        transform: Optional[A.Compose] = None,
        is_test: bool = False,
    ):
        self.image_dir  = Path(image_dir)
        self.image_size = image_size
        self.transform  = transform
        self.is_test    = is_test

        if csv_path is not None:
            self.df = pd.read_csv(csv_path)
        else:
            # Infer from directory listing (test mode)
            ids = [p.stem for p in self.image_dir.glob("*.png")]
            self.df = pd.DataFrame({"id_code": ids})

    def __len__(self) -> int:
        return len(self.df)

    def _find_image(self, id_code: str) -> str:
        """Support both .png and .jpeg extensions."""
        for ext in (".png", ".jpg", ".jpeg"):
            path = self.image_dir / f"{id_code}{ext}"
            if path.exists():
                return str(path)
        raise FileNotFoundError(
            f"No image found for id_code='{id_code}' in {self.image_dir}"
        )

    def __getitem__(self, idx: int):
        row     = self.df.iloc[idx]
        id_code = row["id_code"]

        image   = load_and_preprocess(self._find_image(id_code), self.image_size)

        if self.transform:
            image = self.transform(image=image)["image"]
        else:
            image = torch.tensor(image.transpose(2, 0, 1), dtype=torch.float32) / 255.0

        if self.is_test:
            return image, id_code

        label = int(row["diagnosis"])
        return image, label


# ──────────────────────────────────────────────────────────────
#  DataLoader factory
# ──────────────────────────────────────────────────────────────

def build_dataloaders(
    train_csv: str,
    train_dir: str,
    image_size: int = 224,
    batch_size: int = 32,
    val_split: float = 0.15,
    num_workers: int = 4,
    seed: int = 42,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Split train.csv into train / validation sets and return DataLoaders.

    Returns
    -------
    (train_loader, val_loader)
    """
    from sklearn.model_selection import StratifiedShuffleSplit

    df = pd.read_csv(train_csv)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(sss.split(df, df["diagnosis"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df   = df.iloc[val_idx].reset_index(drop=True)

    # Temporarily save splits to disk so Dataset can read them
    _tmp_train = "data/__tmp_train.csv"
    _tmp_val   = "data/__tmp_val.csv"
    train_df.to_csv(_tmp_train, index=False)
    val_df.to_csv(_tmp_val, index=False)

    train_ds = RetinopathyDataset(
        _tmp_train, train_dir, image_size,
        transform=get_train_transforms(image_size),
    )
    val_ds = RetinopathyDataset(
        _tmp_val, train_dir, image_size,
        transform=get_val_transforms(image_size),
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    return train_loader, val_loader
