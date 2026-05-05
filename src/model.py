"""
src/model.py
══════════════════════════════════════════════════════════════
EfficientNet-B3 backbone with a custom classification head.

Design choices:
  • Uses `timm` for pretrained weights (best community support).
  • Global Average Pooling → Dropout → Linear(num_classes=5).
  • freeze_layers=0 by default → fine-tune the entire network.
  • Compatible with pytorch-grad-cam (exposes `features` attribute).
══════════════════════════════════════════════════════════════
"""

from typing import Optional
import torch
import torch.nn as nn
import timm


# ──────────────────────────────────────────────────────────────
#  Model
# ──────────────────────────────────────────────────────────────

class RetinopathyModel(nn.Module):
    """
    Transfer-learning model for 5-class diabetic retinopathy grading.

    Parameters
    ----------
    backbone_name : timm model identifier, e.g. 'efficientnet_b3'.
    num_classes   : number of output classes (5 for APTOS).
    pretrained    : load ImageNet pretrained weights.
    drop_rate     : dropout probability before the linear head.
    freeze_layers : freeze the first N backbone blocks / children.
                    Set 0 to train all layers from the start.
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b3",
        num_classes: int = 5,
        pretrained: bool = True,
        drop_rate: float = 0.3,
        freeze_layers: int = 0,
    ):
        super().__init__()

        # ── Backbone (feature extractor) ──────────────────────
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,          # remove timm's default head
            global_pool="avg",      # keep GAP layer
            drop_rate=drop_rate,
        )

        # Number of feature channels output by the backbone
        in_features = self.backbone.num_features

        # ── Custom classification head ────────────────────────
        self.head = nn.Sequential(
            nn.Dropout(p=drop_rate),
            nn.Linear(in_features, num_classes),
        )

        # ── Optional layer freezing ───────────────────────────
        if freeze_layers > 0:
            self._freeze_backbone_layers(freeze_layers)

    # ── Forward pass ──────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 3, H, W) float tensor, ImageNet-normalized.

        Returns
        -------
        logits : (B, num_classes) — raw scores (use CrossEntropy loss).
        """
        features = self.backbone(x)   # (B, in_features)
        logits   = self.head(features)
        return logits

    # ── Utilities ─────────────────────────────────────────────

    def _freeze_backbone_layers(self, n: int) -> None:
        """Freeze the first `n` direct children of the backbone."""
        children = list(self.backbone.children())
        for child in children[:n]:
            for param in child.parameters():
                param.requires_grad = False
        print(f"[Model] Froze first {min(n, len(children))} backbone blocks.")

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters (call after warm-up phase)."""
        for param in self.parameters():
            param.requires_grad = True
        print("[Model] All parameters unfrozen.")

    def get_grad_cam_target_layer(self) -> nn.Module:
        """
        Return the last convolutional block — used by Grad-CAM.

        For EfficientNet-B3 (timm) the feature extractor ends with
        `backbone.conv_head` (a 1×1 conv) after the blocks.
        We target the last block for richer spatial resolution.
        """
        # Works for efficientnet_b* architectures in timm
        if hasattr(self.backbone, "blocks"):
            return self.backbone.blocks[-1]
        # Fallback for ResNet-style models
        if hasattr(self.backbone, "layer4"):
            return self.backbone.layer4[-1]
        raise AttributeError(
            "Cannot auto-detect Grad-CAM target layer for this backbone. "
            "Please specify it manually."
        )


# ──────────────────────────────────────────────────────────────
#  Checkpoint helpers
# ──────────────────────────────────────────────────────────────

def save_checkpoint(model: nn.Module, path: str, extra: Optional[dict] = None) -> None:
    """Save model weights (and optional metadata) to disk."""
    payload = {"state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"[Checkpoint] Saved → {path}")


def load_checkpoint(
    model: nn.Module,
    path: str,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Load weights into `model` in-place; returns the full payload dict."""
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["state_dict"])
    print(f"[Checkpoint] Loaded ← {path}")
    return payload


# ──────────────────────────────────────────────────────────────
#  Quick sanity-check
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = RetinopathyModel(backbone_name="efficientnet_b3", pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    out   = model(dummy)
    print(f"Output shape: {out.shape}")   # expected: (2, 5)
    print(f"Grad-CAM target: {model.get_grad_cam_target_layer()}")
