import streamlit as st
import cv2
import numpy as np
import os
import joblib
import pandas as pd
from typing import Tuple, Dict

from feature_extraction_pipeline import LettuceFeatureExtractor

IMG_SIZE = 128
class_names = ["Fresh Water", "Contaminated"]

# Resolve project root and model paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FRESH_AUG_DIR = os.path.join(DATA_DIR, "aug_fresh_water")
MODEL_PATH = os.path.join(MODELS_DIR, "feature_based_classifier.pkl")
EXTRACTOR_PATH = os.path.join(MODELS_DIR, "feature_extractor.pkl")

# Lazy-load model and extractor
_model = None
_extractor = None


def load_artifacts():
    global _model, _extractor
    if _model is None or _extractor is None:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(EXTRACTOR_PATH)):
            st.error("Feature-based model not found. Please run the training script to generate .pkl files.")
        else:
            _model = joblib.load(MODEL_PATH)
            _extractor = joblib.load(EXTRACTOR_PATH)
    return _model, _extractor


@st.cache_data(show_spinner=False)
def compute_fresh_baselines() -> Tuple[pd.DataFrame, str]:
    """Compute per-feature mean and std from aug_fresh_water.
    Returns (df with columns feature, mu, sigma, n), and a status string.
    """
    status = ""
    if not os.path.isdir(FRESH_AUG_DIR):
        return pd.DataFrame(columns=["feature", "mu", "sigma", "n"]), "Fresh directory not found."

    extractor = _extractor or LettuceFeatureExtractor()
    rows = []
    count = 0
    for fname in os.listdir(FRESH_AUG_DIR):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(FRESH_AUG_DIR, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            feats = extractor.extract_all_features(img)
            rows.append(feats)
            count += 1
    if count == 0:
        return pd.DataFrame(columns=["feature", "mu", "sigma", "n"]), "No images in aug_fresh_water."

    mat = np.vstack(rows)
    mu = mat.mean(axis=0)
    sigma = mat.std(axis=0, ddof=0)
    df = pd.DataFrame({
        'feature': extractor.feature_names,
        'mu': mu,
        'sigma': sigma,
        'n': count
    })
    return df, f"Computed from {count} fresh images."


def _build_mu_map(df_baseline: pd.DataFrame) -> Dict[str, float]:
    return {r['feature']: r['mu'] for _, r in df_baseline.iterrows()}


def compute_defect_heatmap(rgb_image: np.ndarray, mu_map: Dict[str, float] | None) -> np.ndarray:
    """Compute a heuristic defect heatmap from per-pixel cues."""
    img = rgb_image.astype(np.float32)

    R = img[:, :, 0]
    G = img[:, :, 1]
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV).astype(np.float32)
    V = hsv[:, :, 2]

    mu_red = float(mu_map.get('mean_red', 135.0)) if mu_map else 135.0
    mu_green = float(mu_map.get('mean_green', 160.0)) if mu_map else 160.0
    mu_value = float(mu_map.get('mean_value', 200.0)) if mu_map else 200.0

    red_excess = np.clip((R - mu_red) / 255.0, 0.0, 1.0)
    green_deficit = np.clip((mu_green - G) / 255.0, 0.0, 1.0)
    low_value = np.clip((mu_value - V) / 255.0, 0.0, 1.0)

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges_f = (edges > 0).astype(np.float32)
    edges_f = cv2.GaussianBlur(edges_f, (3, 3), 0)

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    texture = np.abs(lap)
    if texture.max() > 1e-6:
        texture = texture / (texture.max() + 1e-6)
    texture = cv2.GaussianBlur(texture, (3, 3), 0)

    heat = (
        0.35 * green_deficit +
        0.35 * red_excess +
        0.15 * low_value +
        0.10 * edges_f +
        0.05 * texture
    ).astype(np.float32)

    heat = cv2.GaussianBlur(heat, (5, 5), 0)
    hmin, hmax = float(heat.min()), float(heat.max())
    if hmax - hmin > 1e-6:
        heat = (heat - hmin) / (hmax - hmin)
    else:
        heat = np.zeros_like(heat, dtype=np.float32)

    return heat


def rise_attention_heatmap(rgb_image: np.ndarray, extractor: LettuceFeatureExtractor, model, target_class: int, num_masks: int = 800, grid_size: int = 10, p_keep: float = 0.5, seed: int = 42, gamma: float = 1.2) -> np.ndarray:
    """Improved model-agnostic RISE saliency for feature-based RF model.
    Enhancements:
    - More masks and finer grid for smoother maps
    - Random jitter per mask to avoid grid artifacts
    - Margin weighting (prob_target - max_other) for sharper focus
    - Gamma contrast to emphasize confident regions
    Returns heatmap in [0,1].
    """
    rng = np.random.default_rng(seed)
    H, W, _ = rgb_image.shape

    acc_map = np.zeros((H, W), dtype=np.float32)
    norm_map = np.zeros((H, W), dtype=np.float32)

    for _ in range(num_masks):
        grid = (rng.random((grid_size, grid_size)) < p_keep).astype(np.float32)
        mask = cv2.resize(grid, (W, H), interpolation=cv2.INTER_LINEAR)
        mask = mask[:, :, None]

        # Random jitter (translate up to ~5% of size)
        max_shift_x = int(0.05 * W)
        max_shift_y = int(0.05 * H)
        tx = rng.integers(-max_shift_x, max_shift_x + 1)
        ty = rng.integers(-max_shift_y, max_shift_y + 1)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        mask_j = cv2.warpAffine(mask[:, :, 0], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask_j = np.clip(mask_j, 0.0, 1.0)[:, :, None]

        masked = (rgb_image.astype(np.float32) * mask_j).astype(np.uint8)
        feats = extractor.extract_all_features(masked).reshape(1, -1)
        probs = model.predict_proba(feats)[0]
        prob_t = float(probs[target_class])
        prob_other = float(1.0 - prob_t) if probs.shape[0] == 2 else float(np.max(np.delete(probs, target_class)))
        weight = max(0.0, prob_t - prob_other)  # margin

        acc_map += (mask_j[:, :, 0] * weight).astype(np.float32)
        norm_map += mask_j[:, :, 0].astype(np.float32)

    norm_map = np.where(norm_map < 1e-6, 1.0, norm_map)
    heat = acc_map / norm_map

    hmin, hmax = float(heat.min()), float(heat.max())
    if hmax - hmin > 1e-6:
        heat = (heat - hmin) / (hmax - hmin)
    else:
        heat = np.zeros_like(heat, dtype=np.float32)

    # Gamma to sharpen and smoothing
    heat = np.power(heat, gamma).astype(np.float32)
    heat = cv2.GaussianBlur(heat, (7, 7), 0)
    return heat


# Sidebar with instructions
st.sidebar.title("Instructions")
st.sidebar.info(
    """
    1. Upload a clear image of a lettuce leaf (JPG/PNG).
    2. We extract a 24-dim feature vector (color, texture, edge, shape).
    3. The Random Forest model predicts Fresh vs Contaminated with confidence.
    """
)

st.title("🥬 Lettuce Water Quality Classifier (Feature-Based)")
st.write("Upload a lettuce image to predict if it was grown with **fresh** or **contaminated** water.")

uploaded_file = st.file_uploader("Choose a lettuce image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    model, extractor = load_artifacts()
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, 1)
    bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2, gap="small")
    with col1:
        st.image(rgb, caption='Uploaded Image', width='stretch')

    if model is not None and extractor is not None:
        feature_array = extractor.extract_all_features(rgb)
        features = feature_array.reshape(1, -1)
        probs = model.predict_proba(features)[0]
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])

        st.markdown(f"### Prediction: **{class_names[class_idx]}**")
        st.progress(confidence)
        if class_idx == 0:
            st.success(f"Likely **Fresh Water** (Confidence: {confidence:.2f})")
        else:
            st.warning(f"Likely **Contaminated Water** (Confidence: {confidence:.2f})")

        df_baseline, status = compute_fresh_baselines()
        if status:
            st.caption(status)
        mu_map = _build_mu_map(df_baseline) if not df_baseline.empty else None

        with st.spinner("Computing AI attention heatmap..."):
            heat = rise_attention_heatmap(rgb, extractor, model, target_class=class_idx)

        heat_uint8 = np.uint8(np.clip(heat * 255.0, 0, 255))
        heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
        heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

        opacity = st.slider("Heatmap overlay opacity", 0.0, 1.0, 0.45, 0.05)
        overlay = cv2.addWeighted(rgb, 1.0 - opacity, heat_color, opacity, 0)

        with col2:
            st.image(overlay, caption='Heatmap Overlay', width='stretch')

        with st.expander("Explain this prediction"):
            st.write("This prediction is based on a 24-feature vector summarizing color (RGB/HSV), texture, edges, and shape.")

            rows = []
            mu_map_tbl = {r['feature']: r['mu'] for _, r in df_baseline.iterrows()}
            sd_map = {r['feature']: r['sigma'] for _, r in df_baseline.iterrows()}
            for name, value in zip(extractor.feature_names, feature_array):
                mu = mu_map_tbl.get(name, np.nan)
                sd = sd_map.get(name, np.nan)
                low = mu - sd if np.isfinite(mu) and np.isfinite(sd) else np.nan
                high = mu + sd if np.isfinite(mu) and np.isfinite(sd) else np.nan
                within = (low <= value <= high) if np.isfinite(low) and np.isfinite(high) else None
                rows.append({
                    'feature': name,
                    'value': float(value),
                    'fresh_band_mu±σ': f"[{low:.3f}, {high:.3f}]" if np.isfinite(low) and np.isfinite(high) else 'n/a',
                    'within_mu±σ?': within
                })

            df_features = pd.DataFrame(rows)
            df_display = df_features[['feature', 'value', 'fresh_band_mu±σ', 'within_mu±σ?']]
            st.markdown("#### Extracted features vs. Fresh mean±std (data-driven)")
            st.dataframe(df_display, width='stretch')

            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                df_imp = pd.DataFrame({
                    'feature': extractor.feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False)

                st.markdown("#### Model feature importances")
                st.bar_chart(df_imp.set_index('feature').head(12))

# Footer
st.markdown("---")
st.markdown("<center>Made by Karthik Naik | Feature-based ML</center>", unsafe_allow_html=True)