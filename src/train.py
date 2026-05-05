"""
src/train.py
══════════════════════════════════════════════════════════════
Full training loop for the diabetic retinopathy model.

Features:
  • Weighted CrossEntropy to handle class imbalance.
  • Mixed-precision training (torch.cuda.amp).
  • Cosine annealing / StepLR / ReduceLROnPlateau schedulers.
  • Early stopping based on validation quadratic-weighted kappa.
  • Best model checkpoint saved automatically.
══════════════════════════════════════════════════════════════
Run:
    python -m src.train --config config.yaml
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import yaml
from sklearn.metrics import cohen_kappa_score

from src.dataset import build_dataloaders
from src.model import RetinopathyModel, save_checkpoint


# ──────────────────────────────────────────────────────────────
#  Reproducibility
# ──────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_device() -> torch.device:
    """Pick the best available device: CUDA → MPS → CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────
#  Class-weighted loss
# ──────────────────────────────────────────────────────────────

def compute_class_weights(csv_path: str, num_classes: int = 5) -> torch.Tensor:
    """Inverse-frequency class weights to handle APTOS imbalance."""
    import pandas as pd
    df      = pd.read_csv(csv_path)
    counts  = df["diagnosis"].value_counts().sort_index()
    weights = 1.0 / counts.values.astype(float)
    weights /= weights.sum()          # normalize
    return torch.tensor(weights, dtype=torch.float32)


# ──────────────────────────────────────────────────────────────
#  Scheduler factory
# ──────────────────────────────────────────────────────────────

def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    name = cfg["training"].get("scheduler", "cosine")
    epochs = cfg["training"]["epochs"]

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-7
        )
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=epochs // 3, gamma=0.3
        )
    elif name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, verbose=True
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")


# ──────────────────────────────────────────────────────────────
#  One epoch helpers
# ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    # AMP only supported on CUDA
    use_amp = device.type == "cuda"

    bar = tqdm(loader, desc="  Train", leave=False)
    for images, labels in bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss   = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        preds        = logits.argmax(dim=1)
        correct     += (preds == labels).sum().item()
        total       += labels.size(0)
        running_loss += loss.item() * labels.size(0)
        bar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, all_preds, all_labels = 0.0, [], []
    use_amp = device.type == "cuda"

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss   = criterion(logits, labels)

        preds        = logits.argmax(dim=1)
        running_loss += loss.item() * labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(all_labels)
    kappa    = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    acc      = np.mean(np.array(all_preds) == np.array(all_labels))
    return avg_loss, kappa, acc


# ──────────────────────────────────────────────────────────────
#  Main training routine
# ──────────────────────────────────────────────────────────────

def train(cfg: dict) -> None:
    set_seed(cfg["training"]["seed"])
    device = get_device()
    print(f"[Train] Using device: {device}")

    # pin_memory only works with CUDA
    pin = device.type == "cuda"
    train_loader, val_loader = build_dataloaders(
        train_csv   = cfg["data"]["train_csv"],
        train_dir   = cfg["data"]["train_dir"],
        image_size  = cfg["data"]["image_size"],
        batch_size  = cfg["training"]["batch_size"],
        num_workers = cfg["data"]["num_workers"],
        seed        = cfg["training"]["seed"],
        pin_memory  = pin,
    )

    # ── Model ─────────────────────────────────────────────────
    model = RetinopathyModel(
        backbone_name = cfg["model"]["backbone"],
        num_classes   = cfg["model"]["num_classes"],
        pretrained    = cfg["model"]["pretrained"],
        drop_rate     = cfg["model"]["drop_rate"],
        freeze_layers = cfg["training"]["freeze_layers"],
    ).to(device)

    # ── Resume from checkpoint ────────────────────────────────
    resume_path = cfg["training"].get("resume_from", "")
    if resume_path and Path(resume_path).exists():
        print(f"[Train] Resuming from checkpoint: {resume_path}")
        payload = torch.load(resume_path, map_location=device)
        # Load weights — ignore mismatched head if backbone changed
        try:
            model.load_state_dict(payload["state_dict"])
            print(f"[Train] Loaded full weights (prev kappa={payload.get('val_kappa', 'n/a'):.4f})")
        except RuntimeError:
            # Backbone changed (e.g. B3→B4) — load only matching layers
            state = payload["state_dict"]
            model_state = model.state_dict()
            matched = {k: v for k, v in state.items()
                       if k in model_state and v.shape == model_state[k].shape}
            model_state.update(matched)
            model.load_state_dict(model_state)
            print(f"[Train] Partial weights loaded ({len(matched)}/{len(model_state)} layers).")
    else:
        print("[Train] Training from scratch (pretrained ImageNet weights).")

    # ── Loss ──────────────────────────────────────────────────
    smoothing = float(cfg["training"].get("label_smoothing", 0.0))
    if cfg["training"]["use_weighted_loss"]:
        weights   = compute_class_weights(cfg["data"]["train_csv"]).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
    if smoothing > 0:
        print(f"[Train] Label smoothing = {smoothing}")

    # ── Optimizer ─────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = cfg["training"]["learning_rate"],
        weight_decay = cfg["training"]["weight_decay"],
    )

    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    scaler    = GradScaler("cuda", enabled=(cfg["training"]["amp"] and device.type == "cuda"))

    Path(cfg["paths"]["model_save_dir"]).mkdir(parents=True, exist_ok=True)
    best_kappa = -1.0

    # ── Training loop ─────────────────────────────────────────
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['training']['epochs']}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device
        )
        val_loss, val_kappa, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        # Scheduler step
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_kappa)
        else:
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"  train loss={train_loss:.4f}  acc={train_acc:.3f} | "
            f"val loss={val_loss:.4f}  kappa={val_kappa:.4f}  acc={val_acc:.3f} | "
            f"lr={lr:.2e}"
        )

        # Save best checkpoint
        if val_kappa > best_kappa:
            best_kappa = val_kappa
            save_checkpoint(
                model,
                cfg["paths"]["best_model"],
                extra={"epoch": epoch, "val_kappa": val_kappa},
            )
            print(f"  ✓ New best kappa={best_kappa:.4f} — checkpoint saved.")

    print(f"\n[Train] Done. Best val kappa: {best_kappa:.4f}")


# ──────────────────────────────────────────────────────────────
#  CLI entry-point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Retinopathy Model")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg)
