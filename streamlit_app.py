import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# =========================
# Paths and model loading
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fire_smoke_model.h5")

model = tf.keras.models.load_model(MODEL_PATH)
classes = ["fire", "normal", "smoke"]

# =========================
# Page config
# =========================
st.set_page_config(
    page_title="Warehouse Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top left, #15203b 0%, #0a0f1f 45%, #050814 100%);
        color: #f5f7fb;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 1.2rem;
        max-width: 1400px;
    }

    h1, h2, h3, h4, h5, h6, p, label, div {
        color: #f5f7fb;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 1rem;
        padding: 1rem 1.2rem;
        border-radius: 20px;
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    }

    .glass-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 24px;
        padding: 1.2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.35);
        backdrop-filter: blur(12px);
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
        color: #ffffff;
    }

    .status-box {
        border-radius: 22px;
        padding: 1rem 1.2rem;
        background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
        border: 1px solid rgba(255,255,255,0.08);
    }

    .status-fire {
        color: #ff6b4a;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .status-smoke {
        color: #ff9b4a;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .status-normal {
        color: #6dd17c;
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .metric-big {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1;
        margin: 0.5rem 0 0.8rem 0;
    }

    .subtle {
        color: #b8c0d9;
        font-size: 0.95rem;
    }

    .history-item {
        padding: 0.75rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.08);
    }

    .history-item:last-child {
        border-bottom: none;
    }

    .pill {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-right: 0.35rem;
    }

    .pill-fire {
        background: rgba(255,107,74,0.18);
        color: #ff8a70;
        border: 1px solid rgba(255,107,74,0.35);
    }

    .pill-smoke {
        background: rgba(255,155,74,0.18);
        color: #ffb36e;
        border: 1px solid rgba(255,155,74,0.35);
    }

    .pill-normal {
        background: rgba(109,209,124,0.18);
        color: #87e495;
        border: 1px solid rgba(109,209,124,0.35);
    }

    div[data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.04);
        border: 1px dashed rgba(255,255,255,0.18);
        border-radius: 18px;
        padding: 0.8rem;
    }

    div[data-testid="stSelectbox"] > div,
    div[data-testid="stSlider"] {
        background: transparent;
    }

    .camera-label {
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }

    .camera-sub {
        color: #b8c0d9;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# Helper functions
# =========================
def predict_image(pil_img):
    img = pil_img.convert("RGB").resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array, verbose=0)
    pred_idx = int(np.argmax(preds))
    pred_class = classes[pred_idx]
    confidence = float(np.max(preds))
    return pred_class, confidence

def get_status_class(pred_class):
    if pred_class == "fire":
        return "status-fire"
    if pred_class == "smoke":
        return "status-smoke"
    return "status-normal"

def get_explanation(pred_class):
    if pred_class == "fire":
        return "Bright flame-like regions and strong orange/yellow intensity patterns detected in the scene."
    if pred_class == "smoke":
        return "Smoke-like haze and low-contrast cloudy texture detected in part of the warehouse image."
    return "No strong fire or smoke visual patterns were detected in this frame."

# =========================
# Header
# =========================
st.markdown('<div class="main-title">🔥 Warehouse Fire & Smoke Detection</div>', unsafe_allow_html=True)

# Sidebar-like controls in main layout
left_col, center_col, right_col = st.columns([1.15, 2.7, 1.35], gap="large")

# =========================
# Left controls panel
# =========================
with left_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Controls</div>', unsafe_allow_html=True)

    selected_camera = st.selectbox(
        "Select Camera",
        ["Camera 01 - Entrance", "Camera 02 - Storage", "Camera 03 - Loading Zone"]
    )

    alert_threshold = st.slider("Alert Threshold (%)", 50, 99, 70)

    scenario = st.selectbox(
        "Demo Scenario",
        ["Auto", "Normal", "Smoke", "Fire"]
    )

    st.markdown("###")
    st.markdown("**Legend**")
    st.markdown(
        """
        <span class="pill pill-normal">Normal</span>
        <span class="pill pill-smoke">Smoke</span>
        <span class="pill pill-fire">Fire</span>
        """,
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# Center main panel
# =========================
with center_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown(
        f'<div class="camera-label">{selected_camera} <span class="camera-sub">(Simulated Live)</span></div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader("Upload warehouse image", type=["jpg", "jpeg", "png"])

    image_to_use = None

    if uploaded_file is not None:
        image_to_use = Image.open(uploaded_file).convert("RGB")
    else:
        st.info("Upload an image to simulate a live warehouse camera frame.")

    if image_to_use is not None:
        st.image(image_to_use, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# Prediction logic
# =========================
pred_class = None
confidence = None

if uploaded_file is not None:
    pred_class, confidence = predict_image(image_to_use)

    if scenario != "Auto":
        pred_class = scenario.lower()

# =========================
# Right status panel
# =========================
with right_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">STATUS</div>', unsafe_allow_html=True)

    if pred_class is None:
        st.markdown('<div class="status-box">', unsafe_allow_html=True)
        st.markdown('<div class="subtle">No image analyzed yet.</div>', unsafe_allow_html=True)
        st.markdown('<div class="metric-big">--</div>', unsafe_allow_html=True)
        st.markdown('<div class="subtle">Upload an image to start detection.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        css_class = get_status_class(pred_class)
        label = pred_class.upper() + " DETECTED" if pred_class != "normal" else "NORMAL"

        st.markdown('<div class="status-box">', unsafe_allow_html=True)
        st.markdown(f'<div class="{css_class}">{label}</div>', unsafe_allow_html=True)
        st.markdown('<div class="subtle">Confidence</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-big">{confidence:.0%}</div>', unsafe_allow_html=True)

        st.markdown("**Explanation**")
        st.write(get_explanation(pred_class))

        c1, c2 = st.columns(2)
        with c1:
            st.button("Confirm", use_container_width=True)
        with c2:
            st.button("False Alarm", use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("###")
    st.markdown('<div class="section-title">ALERT HISTORY</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="history-item">
            <div><strong>04/24/2026 14:32</strong></div>
            <div class="subtle">Camera 03 — Smoke Detected — 87%</div>
        </div>
        <div class="history-item">
            <div><strong>04/24/2026 10:15</strong></div>
            <div class="subtle">Camera 02 — False Alarm</div>
        </div>
        <div class="history-item">
            <div><strong>04/22/2026 08:47</strong></div>
            <div class="subtle">Camera 01 — Fire Detected — 93%</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)