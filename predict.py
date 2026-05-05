"""
predict.py  —  Nitro AI Judge · Inference Script
══════════════════════════════════════════════════════════════
Generates the submission CSV required by Nitro AI platform.

Output format (STRICT):
    subtaskID  | datapointID | answer
    -----------|-------------|-------
    5          | <id_code>   | 0-4

Usage:
    python predict.py \
        --checkpoint models/checkpoints/best_model.pth \
        --test_csv   data/test.csv \
        --test_dir   data/test \
        --output     submission.csv \
        --subtask_id 5
══════════════════════════════════════════════════════════════
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.model import RetinopathyModel, load_checkpoint


# ──────────────────────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────────────────────

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)


# ──────────────────────────────────────────────────────────────
#  Preprocessing (mirrors src/dataset.py exactly)
# ──────────────────────────────────────────────────────────────

def crop_black_borders(image: np.ndarray, tolerance: int = 7) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    mask = gray > tolerance
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return image
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return image[r0:r1 + 1, c0:c1 + 1]


def load_image(path: str, image_size: int) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    img = crop_black_borders(img)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LANCZOS4)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def get_tta_transforms(image_size: int):
    """3-crop TTA: no-flip, h-flip, v-flip."""
    base = [
        A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ToTensorV2(),
    ]
    return [
        A.Compose(base),
        A.Compose([A.HorizontalFlip(p=1.0)] + base),
        A.Compose([A.VerticalFlip(p=1.0)] + base),
    ]


# ──────────────────────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────────────────────

class TestDataset(Dataset):
    EXTS = (".png", ".jpg", ".jpeg")

    def __init__(self, csv_path: str, image_dir: str, image_size: int = 224):
        self.image_dir  = Path(image_dir)
        self.image_size = image_size
        df = pd.read_csv(csv_path)
        # Support both 'id_code' and 'datapointID' column names
        id_col = "id_code" if "id_code" in df.columns else df.columns[0]
        self.ids = df[id_col].tolist()

    def __len__(self):
        return len(self.ids)

    def _find(self, id_code: str) -> str:
        for ext in self.EXTS:
            p = self.image_dir / f"{id_code}{ext}"
            if p.exists():
                return str(p)
        raise FileNotFoundError(f"Image not found for id={id_code} in {self.image_dir}")

    def __getitem__(self, idx: int):
        id_code = self.ids[idx]
        img = load_image(self._find(id_code), self.image_size)
        return img, id_code


# ──────────────────────────────────────────────────────────────
#  Device
# ──────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────
#  Inference with TTA
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    dataset: TestDataset,
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 0,
    use_tta: bool = True,
) -> tuple:
    """
    Returns (ids, predictions) as parallel lists.
    Uses 3-augment TTA by default; set use_tta=False to skip.
    """
    model.eval()
    tta_transforms = get_tta_transforms(dataset.image_size) if use_tta else \
        get_tta_transforms(dataset.image_size)[:1]

    # Accumulate softmax scores across TTA passes
    all_ids = dataset.ids
    accum = np.zeros((len(dataset), 5), dtype=np.float32)

    for tfm in tta_transforms:
        probs_pass = []
        loader = DataLoader(
            _TFMDataset(dataset, tfm),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        for images, _ in loader:
            images = images.to(device)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            probs_pass.append(probs)
        accum += np.vstack(probs_pass)

    preds = accum.argmax(axis=1).tolist()
    return all_ids, preds


class _TFMDataset(Dataset):
    """Wraps TestDataset with a specific albumentations transform."""
    def __init__(self, base: TestDataset, transform: A.Compose):
        self.base = base
        self.tfm  = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        img, id_code = self.base[idx]
        tensor = self.tfm(image=img)["image"]
        return tensor, id_code


# ──────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Nitro AI — Inference Script")
    parser.add_argument("--checkpoint",  type=str, default="models/checkpoints/best_model.pth")
    parser.add_argument("--config",      type=str, default="config.yaml")
    parser.add_argument("--test_csv",    type=str, default="data/test.csv")
    parser.add_argument("--test_dir",    type=str, default="data/test")
    parser.add_argument("--output",      type=str, default="submission.csv")
    parser.add_argument("--subtask_id",  type=int, default=5,
                        help="Nitro AI subtask number (default: 5)")
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--image_size",  type=int, default=224)
    parser.add_argument("--no_tta",      action="store_true",
                        help="Disable test-time augmentation")
    args = parser.parse_args()

    # ── Config & device ───────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    print(f"[Predict] Device: {device}")

    # ── Model ─────────────────────────────────────────────────
    model = RetinopathyModel(
        backbone_name = cfg["model"]["backbone"],
        num_classes   = cfg["model"]["num_classes"],
        pretrained    = False,
        drop_rate     = cfg["model"]["drop_rate"],
    ).to(device)

    load_checkpoint(model, args.checkpoint, device)
    model.eval()
    print(f"[Predict] Checkpoint loaded: {args.checkpoint}")

    # ── Dataset ───────────────────────────────────────────────
    dataset = TestDataset(args.test_csv, args.test_dir, args.image_size)
    print(f"[Predict] Test images: {len(dataset)}")

    # ── Inference ─────────────────────────────────────────────
    use_tta = not args.no_tta
    print(f"[Predict] TTA: {'ON (3 passes)' if use_tta else 'OFF'}")
    ids, preds = run_inference(
        model, dataset, device,
        batch_size=args.batch_size,
        num_workers=0,
        use_tta=use_tta,
    )

    # ── Build submission CSV (STRICT Nitro AI format) ─────────
    # Columns: subtaskID | datapointID | answer  (exactly, in this order)
    df_out = pd.DataFrame({
        "subtaskID":   [args.subtask_id] * len(ids),
        "datapointID": ids,
        "answer":      preds,
    })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)

    # ── Verification ──────────────────────────────────────────
    verification = pd.read_csv(out_path)
    assert list(verification.columns) == ["subtaskID", "datapointID", "answer"], \
        "CRITICAL: CSV column names do not match Nitro AI requirements!"
    assert len(verification) == len(ids), "Row count mismatch!"

    print(f"\n[Predict] ✓ Submission saved → {out_path}")
    print(f"[Predict] ✓ Rows: {len(df_out)}  |  Columns: {list(df_out.columns)}")
    print(f"[Predict] ✓ Class distribution:\n{df_out['answer'].value_counts().sort_index().to_string()}")
    print(f"\n[Predict] Preview (first 5 rows):\n{df_out.head().to_string(index=False)}")


if __name__ == "__main__":
    main()
