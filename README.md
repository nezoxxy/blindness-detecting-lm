# Blindness Detecting LM

> Deep Learning system for **Diabetic Retinopathy** grading from retinal fundus images.  
> 5-class classification (Grade 0–4) · EfficientNet-B3 · Grad-CAM XAI · Streamlit Demo

---

## Project structure

```
blindness-detecting-lm/
├── data/
│   ├── train/          # APTOS 2019 training images (.png)
│   ├── test/           # Test images
│   └── train.csv       # id_code, diagnosis columns
├── src/
│   ├── __init__.py
│   ├── dataset.py      # Custom Dataset + DataLoaders + augmentation
│   ├── model.py        # EfficientNet-B3 backbone + classification head
│   ├── train.py        # Training loop (AMP, weighted loss, kappa)
│   └── explainability.py  # Grad-CAM pipeline
├── models/
│   └── checkpoints/    # Saved .pth files
├── notebooks/          # Jupyter exploration notebooks
├── app.py              # Streamlit demo application
├── config.yaml         # Central training configuration
└── requirements.txt
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download dataset

Download **APTOS 2019 Blindness Detection** from Kaggle:

```bash
kaggle competitions download -c aptos2019-blindness-detection
unzip aptos2019-blindness-detection.zip -d data/
```

Expected layout after extraction:
```
data/
  train_images/   → rename to  data/train/
  test_images/    → rename to  data/test/
  train.csv
  test.csv
```

### 3. Train the model

```bash
python -m src.train --config config.yaml
```

The best checkpoint is saved to `models/checkpoints/best_model.pth`.

### 4. Run the demo

```bash
streamlit run app.py
```

---

## Class labels

| Grade | Name                | Description                          |
|-------|---------------------|--------------------------------------|
| 0     | No DR               | No signs detected                    |
| 1     | Mild                | Microaneurysms only                  |
| 2     | Moderate            | More than microaneurysms             |
| 3     | Severe              | High risk of progression             |
| 4     | Proliferative DR    | New vessels — urgent treatment       |

---

## Key technical highlights

- **Backbone**: EfficientNet-B3 pretrained on ImageNet (via `timm`)
- **Augmentation**: `albumentations` — flips, rotations, color jitter, dropout
- **Preprocessing**: Black-border cropping of fundus images
- **Loss**: Weighted CrossEntropy (handles APTOS class imbalance)
- **Metric**: Quadratic Weighted Cohen's Kappa (official APTOS metric)
- **Explainability**: Grad-CAM on the last convolutional block
- **Training**: Mixed precision (AMP), CosineAnnealingLR, early checkpoint saving

---

## Configuration

All hyperparameters are in `config.yaml` — no need to touch source files.

---

*Built with PyTorch · albumentations · timm · pytorch-grad-cam · Streamlit*
