# Blindness Detecting LM

> Deep Learning system for **Diabetic Retinopathy** grading from retinal fundus images.  
> 5-class classification (Grade 0–4) · EfficientNet-B3 · Transfer Learning · Grad-CAM XAI · Streamlit Demo

---

## Results

| Metric | Value |
|--------|-------|
| Backbone | EfficientNet-B3 (ImageNet pretrained) |
| Classes | 5 (Grade 0 – Grade 4) |
| Val Quadratic Kappa | ~0.88 |
| Explainability | Grad-CAM (last conv block) |
| Submission format | `subtaskID`, `datapointID`, `answer` CSV |

---

## Project Structure

```
blindness-detecting-lm/
├── app.py                  # Streamlit demo (upload → diagnosis → Grad-CAM)
├── predict.py              # Nitro AI inference → submission.csv
├── config.yaml             # All hyperparameters in one place
├── requirements.txt
├── src/
│   ├── model.py            # EfficientNet-B3 + 5-class head (timm)
│   ├── dataset.py          # Black-border crop, resize 224×224, albumentations
│   ├── train.py            # Weighted CrossEntropy, CosineAnnealingLR, kappa/acc
│   └── explainability.py   # pytorch-grad-cam overlay pipeline
├── models/
│   └── checkpoints/
│       └── best_model.pth  # Best checkpoint (Git LFS, 41 MB)
└── data/                   # Not tracked (APTOS 2019 dataset)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit demo

```bash
streamlit run app.py
```

Upload a retinal fundus image → get diagnosis (Grade 0–4) + confidence + Grad-CAM heatmap.

### 3. Generate Nitro AI submission

```bash
python predict.py \
  --checkpoint models/checkpoints/best_model.pth \
  --test_csv   data/test.csv \
  --test_dir   data/test \
  --output     submission.csv \
  --subtask_id 5
```

Output CSV columns: `subtaskID`, `datapointID`, `answer` — exactly as required by Nitro AI Judge.

### 4. Train from scratch

```bash
# Download APTOS 2019 from Kaggle first:
kaggle competitions download -c aptos2019-blindness-detection

python -m src.train --config config.yaml
```

---

## Architecture

```
Input (224×224×3)
    │
    ▼
EfficientNet-B3 (timm, ImageNet pretrained)
    │  backbone.blocks[0..6] — fine-tuned fully
    │
    ▼
Global Average Pooling
    │
    ▼
Dropout(0.3)
    │
    ▼
Linear(1536 → 5)   ← replaced head
    │
    ▼
Logits [B, 5]
```

**Grad-CAM target layer:** `backbone.blocks[-1]` (last MBConv block)

---

## Class Labels

| Grade | Name             | Description                     |
|-------|------------------|---------------------------------|
| 0     | No DR            | No signs detected               |
| 1     | Mild             | Microaneurysms only             |
| 2     | Moderate         | More than microaneurysms        |
| 3     | Severe           | High risk of progression        |
| 4     | Proliferative DR | New vessels — urgent treatment  |

---

## Key Technical Choices

| Component | Implementation |
|-----------|---------------|
| Backbone | `timm.create_model("efficientnet_b3", pretrained=True)` |
| Augmentation | albumentations: HFlip, VFlip, Rotate90, Affine, BrightnessContrast, HSV, GaussNoise, CoarseDropout |
| Preprocessing | Black-border crop (threshold mask) → LANCZOS resize to 224×224 |
| Loss | `CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)` |
| Optimizer | AdamW, lr=3e-5, weight_decay=1e-5 |
| Scheduler | CosineAnnealingLR |
| AMP | `torch.cuda.amp` (CUDA only) |
| Metrics | Quadratic Weighted Kappa + Accuracy |
| XAI | `pytorch-grad-cam` → GradCAM on last conv block |
| TTA | 3-pass TTA in predict.py (original + H-flip + V-flip) |

---

## Submission Format (Nitro AI)

`predict.py` generates a CSV with exactly 3 columns:

```csv
subtaskID,datapointID,answer
5,0005cfc8afb6,2
5,003f0afdcd15,0
...
```

Built-in assertion verifies column names before saving.

---

*PyTorch · timm · albumentations · pytorch-grad-cam · Streamlit · Git LFS*
