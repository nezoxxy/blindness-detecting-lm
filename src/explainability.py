"""
src/explainability.py
══════════════════════════════════════════════════════════════
Grad-CAM visualization for the retinopathy model.

What Grad-CAM does (quick summary for the jury):
  1. Run a forward pass and compute the score for the predicted class.
  2. Back-propagate gradients to the chosen convolutional layer.
  3. Average the gradients over the spatial dimensions → channel weights.
  4. Weight each activation map by its importance score and sum them.
  5. Apply ReLU + normalize → heat map in [0, 1].
  6. Upscale and overlay on the original image with a color map.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization", ICCV 2017.
══════════════════════════════════════════════════════════════
"""

from typing import Optional, Tuple
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image

# pytorch-grad-cam library (pip install grad-cam)
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ──────────────────────────────────────────────────────────────
#  ImageNet denormalization (needed to reconstruct the raw image)
# ──────────────────────────────────────────────────────────────

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a normalized (C, H, W) float tensor back to a
    (H, W, 3) uint8 RGB numpy array suitable for overlay.
    """
    img = tensor.cpu().numpy().transpose(1, 2, 0)  # (H, W, C)
    img = (img * _STD + _MEAN).clip(0, 1)           # de-normalize
    return (img * 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────
#  Core Grad-CAM function
# ──────────────────────────────────────────────────────────────

def generate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Run Grad-CAM on a single image and produce a heatmap overlay.

    Parameters
    ----------
    model        : the RetinopathyModel (in eval mode, on correct device).
    image_tensor : (1, 3, H, W) or (3, H, W) float tensor, normalized.
    target_class : which class to explain; None → use the predicted class.
    use_cuda     : whether the model is on GPU.

    Returns
    -------
    overlay      : (H, W, 3) uint8 RGB — original image with heatmap overlay.
    heatmap_rgb  : (H, W, 3) uint8 RGB — pure heatmap (no overlay).
    pred_class   : integer index of the predicted class.
    probs        : (num_classes,) float32 probability array (softmax).
    """
    model.eval()

    # Ensure batch dimension
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)

    # ── 1. Forward pass to get prediction ────────────────────
    with torch.no_grad():
        logits = model(image_tensor)
        probs  = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_class = int(np.argmax(probs))

    class_to_explain = target_class if target_class is not None else pred_class

    # ── 2. Identify the Grad-CAM target layer ────────────────
    target_layer = model.get_grad_cam_target_layer()

    # ── 3. Run Grad-CAM ───────────────────────────────────────
    cam = GradCAM(
        model=model,
        target_layers=[target_layer],
    )
    targets    = [ClassifierOutputTarget(class_to_explain)]
    grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0]  # shape: (H, W)

    # ── 4. Build overlay ──────────────────────────────────────
    raw_image = denormalize(image_tensor.squeeze(0)).astype(np.float32) / 255.0

    # Colorized pure heatmap (jet colormap, uint8)
    heatmap_norm = np.uint8(255 * grayscale_cam)
    heatmap_rgb  = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    heatmap_rgb  = cv2.cvtColor(heatmap_rgb, cv2.COLOR_BGR2RGB)

    # Overlay heatmap on original image
    overlay = show_cam_on_image(raw_image, grayscale_cam, use_rgb=True)

    return overlay, heatmap_rgb, pred_class, probs


# ──────────────────────────────────────────────────────────────
#  High-level convenience: process a PIL image directly
# ──────────────────────────────────────────────────────────────

def explain_pil_image(
    model: nn.Module,
    pil_image: Image.Image,
    image_size: int = 224,
    device: torch.device = torch.device("cpu"),
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Full pipeline from a raw PIL image to Grad-CAM output.

    Steps performed internally:
      crop black borders → resize → normalize → Grad-CAM.

    Parameters
    ----------
    model      : RetinopathyModel loaded with weights.
    pil_image  : PIL.Image in RGB.
    image_size : resize target (must match training size).
    device     : torch device.
    target_class : None → use predicted class.

    Returns
    -------
    Same 4-tuple as `generate_gradcam`.
    """
    from src.dataset import crop_black_borders
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    # ── Pre-process ───────────────────────────────────────────
    img_np = np.array(pil_image.convert("RGB"))

    # BGR for cv2 crop (color order irrelevant for luma mask)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_bgr = crop_black_borders(img_bgr)
    img_bgr = cv2.resize(img_bgr, (image_size, image_size),
                         interpolation=cv2.INTER_LANCZOS4)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ── Normalize ─────────────────────────────────────────────
    transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    tensor = transform(image=img_rgb)["image"].unsqueeze(0).to(device)

    model = model.to(device)

    return generate_gradcam(model, tensor, target_class)
