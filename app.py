"""
app.py — Blindness Detecting LM  |  Streamlit Demo
══════════════════════════════════════════════════════════════
Interactive demo for diabetic retinopathy grading with
EfficientNet-B3 + Grad-CAM explainability.

Run:
    streamlit run app.py
══════════════════════════════════════════════════════════════
"""

import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import yaml
from PIL import Image
import plotly.graph_objects as go

# Ensure src/ is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.model import RetinopathyModel, load_checkpoint
from src.explainability import explain_pil_image

# ──────────────────────────────────────────────────────────────
#  Page config
# ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Blindness Detecting LM",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
#  Custom CSS — premium dark UI
# ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* ── Global ── */
  [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0d0d1a 0%, #0a0a1f 50%, #0d0d1a 100%);
    font-family: 'Inter', 'Segoe UI', sans-serif;
  }
  [data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
  }

  /* ── Header banner ── */
  .hero-banner {
    background: linear-gradient(120deg, #1a0533 0%, #0d1f4d 50%, #1a0533 100%);
    border: 1px solid rgba(130,80,255,0.3);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
  }
  .hero-banner h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
  }
  .hero-banner p {
    color: rgba(255,255,255,0.55);
    font-size: 1rem;
    margin: 0;
  }

  /* ── Cards ── */
  .result-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
  }
  .diag-badge {
    display: inline-block;
    padding: 0.45rem 1.2rem;
    border-radius: 50px;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: 0.3px;
  }

  /* ── Severity colors ── */
  .sev-0 { background:#064e3b; color:#6ee7b7; border:1px solid #059669; }
  .sev-1 { background:#713f12; color:#fde68a; border:1px solid #d97706; }
  .sev-2 { background:#78350f; color:#fcd34d; border:1px solid #f59e0b; }
  .sev-3 { background:#7c2d12; color:#fca5a5; border:1px solid #ef4444; }
  .sev-4 { background:#4c0519; color:#f9a8d4; border:1px solid #e11d48; }

  /* ── Metric cards ── */
  .metric-row { display:flex; gap:1rem; margin-top:1rem; }
  .metric-box {
    flex:1; background:rgba(255,255,255,0.04);
    border:1px solid rgba(255,255,255,0.08);
    border-radius:10px; padding:0.9rem 1.2rem; text-align:center;
  }
  .metric-box .val {
    font-size:1.6rem; font-weight:800; color:#a78bfa;
  }
  .metric-box .lbl {
    font-size:0.78rem; color:rgba(255,255,255,0.45);
    text-transform:uppercase; letter-spacing:0.8px; margin-top:2px;
  }

  /* ── Upload zone ── */
  [data-testid="stFileUploader"] {
    border: 2px dashed rgba(130,80,255,0.4) !important;
    border-radius: 12px !important;
    background: rgba(130,80,255,0.05) !important;
  }

  /* ── Section label ── */
  .section-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: rgba(255,255,255,0.35);
    margin-bottom: 0.5rem;
  }

  hr { border-color: rgba(255,255,255,0.07); }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────────────────────

CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}
CLASS_DESC = {
    0: "No signs of diabetic retinopathy detected.",
    1: "Mild non-proliferative: microaneurysms only.",
    2: "Moderate NPDR: more than just microaneurysms.",
    3: "Severe NPDR: high risk of progression.",
    4: "Proliferative DR: new vessel growth — urgent treatment required.",
}
SEV_COLOR  = ["#059669", "#d97706", "#f59e0b", "#ef4444", "#e11d48"]
SEV_CLASS  = ["sev-0", "sev-1", "sev-2", "sev-3", "sev-4"]

DEFAULT_CFG = "config.yaml"

# ──────────────────────────────────────────────────────────────
#  Model loader (cached across re-runs)
# ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str, cfg_path: str = DEFAULT_CFG):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = RetinopathyModel(
        backbone_name = cfg["model"]["backbone"],
        num_classes   = cfg["model"]["num_classes"],
        pretrained    = False,
        drop_rate     = cfg["model"]["drop_rate"],
    ).to(device)

    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    return model, device, cfg


# ──────────────────────────────────────────────────────────────
#  Probability bar chart (Plotly)
# ──────────────────────────────────────────────────────────────

def prob_chart(probs: np.ndarray) -> go.Figure:
    labels = [f"{i}: {CLASS_NAMES[i]}" for i in range(5)]
    colors = SEV_COLOR

    fig = go.Figure(go.Bar(
        x=probs * 100,
        y=labels,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.1)", width=0.5),
        ),
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="outside",
        textfont=dict(color="white", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=60, t=10, b=10),
        xaxis=dict(
            range=[0, 110],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        yaxis=dict(
            tickfont=dict(color="rgba(255,255,255,0.75)", size=12),
            showgrid=False,
        ),
        height=220,
        bargap=0.35,
    )
    return fig


# ──────────────────────────────────────────────────────────────
#  Hero banner
# ──────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero-banner">
  <h1>Blindness Detecting LM</h1>
  <p>Diabetic Retinopathy Grading · EfficientNet-B3 · Grad-CAM Explainability</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
#  Sidebar — model settings
# ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Settings")
    st.divider()

    checkpoint_path = st.text_input(
        "Model checkpoint path",
        value="models/checkpoints/best_model.pth",
        help="Path to a .pth file produced by src/train.py",
    )

    show_heatmap = st.toggle("Show standalone heatmap", value=False)
    target_override = st.selectbox(
        "Grad-CAM target class",
        options=["Auto (predicted)"] + [f"{k}: {v}" for k, v in CLASS_NAMES.items()],
        index=0,
    )
    image_size = st.select_slider(
        "Inference image size", options=[224, 256, 300, 380], value=224
    )

    st.divider()
    st.markdown("""
    <small style='color:rgba(255,255,255,0.3)'>
    APTOS 2019 · PyTorch · Grad-CAM<br>
    Blindness Detecting LM — Demo
    </small>
    """, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
#  Main area
# ──────────────────────────────────────────────────────────────

col_upload, col_results = st.columns([1, 1.6], gap="large")

with col_upload:
    st.markdown('<div class="section-label">Upload fundus image</div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader(
        " ",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )
    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        st.image(pil_img, caption="Original image", use_container_width=True)

with col_results:
    if not uploaded:
        st.info("Upload a retinal fundus photograph to get started.")
        st.stop()

    # ── Load model ────────────────────────────────────────────
    checkpoint_exists = Path(checkpoint_path).exists()
    if not checkpoint_exists:
        st.error(
            f"Checkpoint not found: `{checkpoint_path}`\n\n"
            "Train the model first:\n```bash\npython -m src.train --config config.yaml\n```"
        )
        st.stop()

    with st.spinner("Loading model…"):
        model, device, cfg = load_model(checkpoint_path)

    # ── Grad-CAM target ───────────────────────────────────────
    target_class = None
    if target_override != "Auto (predicted)":
        target_class = int(target_override.split(":")[0])

    # ── Inference + Grad-CAM ─────────────────────────────────
    with st.spinner("Running inference + Grad-CAM…"):
        overlay, heatmap_rgb, pred_class, probs = explain_pil_image(
            model=model,
            pil_image=pil_img,
            image_size=image_size,
            device=device,
            target_class=target_class,
        )

    confidence = float(probs[pred_class]) * 100

    # ── Diagnosis card ────────────────────────────────────────
    st.markdown(f"""
    <div class="result-card">
      <div class="section-label">Diagnosis</div>
      <span class="diag-badge {SEV_CLASS[pred_class]}">
        Grade {pred_class} — {CLASS_NAMES[pred_class]}
      </span>
      <p style="color:rgba(255,255,255,0.6);margin:0.7rem 0 0 0;font-size:0.92rem;">
        {CLASS_DESC[pred_class]}
      </p>
      <div class="metric-row">
        <div class="metric-box">
          <div class="val">{confidence:.1f}%</div>
          <div class="lbl">Confidence</div>
        </div>
        <div class="metric-box">
          <div class="val">{pred_class}</div>
          <div class="lbl">Grade (0–4)</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Probability chart ─────────────────────────────────────
    st.markdown("#### Class probabilities")
    st.plotly_chart(prob_chart(probs), use_container_width=True, config={"displayModeBar": False})

# ──────────────────────────────────────────────────────────────
#  Full-width image comparison: original | Grad-CAM overlay
# ──────────────────────────────────────────────────────────────
st.divider()
st.markdown("### Grad-CAM Explainability")
st.markdown(
    "<small style='color:rgba(255,255,255,0.4)'>"
    "Grad-CAM highlights regions the model focused on when making its prediction. "
    "Red/yellow areas indicate high attention; blue areas indicate low attention."
    "</small>",
    unsafe_allow_html=True,
)

img_cols = [2, 2] if not show_heatmap else [2, 2, 2]
cols = st.columns(img_cols, gap="medium")

with cols[0]:
    st.markdown('<div class="section-label">Original</div>', unsafe_allow_html=True)
    st.image(pil_img, use_container_width=True)

with cols[1]:
    st.markdown('<div class="section-label">Grad-CAM Overlay</div>', unsafe_allow_html=True)
    st.image(overlay, use_container_width=True)

if show_heatmap:
    with cols[2]:
        st.markdown('<div class="section-label">Raw Heatmap</div>', unsafe_allow_html=True)
        st.image(heatmap_rgb, use_container_width=True)

# ──────────────────────────────────────────────────────────────
#  Footer
# ──────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small style='color:rgba(255,255,255,0.2)'>"
    "Blindness Detecting LM · APTOS 2019 · EfficientNet-B3 · Grad-CAM · PyTorch"
    "</small></center>",
    unsafe_allow_html=True,
)
