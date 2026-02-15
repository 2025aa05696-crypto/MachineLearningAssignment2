"""
Streamlit Web Application – Phishing Website Detection
========================================================
ML Assignment 2 | BITS Pilani M.Tech AIML

This app loads pre-trained model .pkl files at startup (trained offline via
train_all_models_offline.py) and uses them to predict on uploaded test data.
No re-training happens inside the app.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

# ═══════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "model")
COMPARISON_CSV = os.path.join(BASE_DIR, "model_comparison_results.csv")
TEST_DATA_CSV = os.path.join(BASE_DIR, "test_data.csv")

# ═══════════════════════════════════════════════════════════════
# MODEL REGISTRY  (key shown in dropdown → pkl filename)
# ═══════════════════════════════════════════════════════════════
MODEL_REGISTRY = {
    "Logistic Regression": {"file": "logistic_regression.pkl", "needs_scaling": True},
    "Decision Tree":       {"file": "decision_tree.pkl",       "needs_scaling": False},
    "KNN":                 {"file": "knn.pkl",                 "needs_scaling": True},
    "Naive Bayes":         {"file": "naive_bayes.pkl",         "needs_scaling": False},
    "Random Forest":       {"file": "random_forest.pkl",       "needs_scaling": False},
    "XGBoost":             {"file": "xgboost.pkl",             "needs_scaling": False},
}


# ═══════════════════════════════════════════════════════════════
# LOAD MODELS + SCALER AT STARTUP  (cached so it runs only once)
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def load_all_models():
    """Load every .pkl model and the scaler from the model/ directory."""
    loaded = {}
    for display_name, spec in MODEL_REGISTRY.items():
        pkl_path = os.path.join(MODELS_DIR, spec["file"])
        try:
            loaded[display_name] = joblib.load(pkl_path)
        except Exception as e:
            loaded[display_name] = None
            st.warning(f"Could not load {display_name}: {e}")
    # Scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    scaler = None
    try:
        scaler = joblib.load(scaler_path)
    except Exception:
        pass
    return loaded, scaler


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════
def parse_uploaded_csv(uploaded_file):
    """Read uploaded CSV, drop 'url' if present, return (X DataFrame, y array)."""
    df = pd.read_csv(uploaded_file)
    if "url" in df.columns:
        df = df.drop(columns=["url"])
    X = df.drop(columns=["status"])
    y = df["status"]
    if not pd.api.types.is_numeric_dtype(y):
        y = y.map({"legitimate": 0, "phishing": 1})
    return X, y.values


def compute_metrics(y_true, y_pred, y_prob):
    """Compute the 6 required evaluation metrics."""
    return {
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "AUC":       round(roc_auc_score(y_true, y_prob), 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall":    round(recall_score(y_true, y_pred), 4),
        "F1":        round(f1_score(y_true, y_pred), 4),
        "MCC":       round(matthews_corrcoef(y_true, y_pred), 4),
    }


def predict_with_model(model, X, needs_scaling, scaler):
    """Run prediction using a pre-trained model. Scale features if needed."""
    X_input = scaler.transform(X) if (needs_scaling and scaler is not None) else X
    y_pred = model.predict(X_input)
    y_prob = model.predict_proba(X_input)[:, 1]
    return y_pred, y_prob


# ═══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Web Security Analyzer - ML Platform",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS - Redesigned UI ──
st.markdown("""
<style>
    #MainMenu, header, footer {visibility: hidden;}
    [data-testid="collapsedControl"] {display: none !important;}
    section[data-testid="stSidebar"] button[kind="header"] {display: none !important;}
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {display: none !important;}
    
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 1rem !important;
        max-width: 95% !important;
    }
    
    .element-container {margin-bottom: 0.5rem !important;}
    div[data-testid="stVerticalBlock"] > div {gap: 0.5rem !important;}
    
    /* Metric Cards with New Design */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        border: 2px solid rgba(76, 175, 80, 0.3);
        border-radius: 15px;
        padding: 15px 18px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    div[data-testid="stMetric"]:hover {
        border-color: rgba(76, 175, 80, 0.6);
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(76, 175, 80, 0.2);
    }
    
    div[data-testid="stMetric"] label {
        color: #90caf9 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 500;
    }
    
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        color: #4caf50 !important;
        font-weight: 800;
        text-shadow: 0 0 10px rgba(76, 175, 80, 0.3);
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(to bottom, #1a237e 0%, #283593 50%, #3949ab 100%);
        min-width: 300px !important;
        max-width: 340px !important;
        border-right: 3px solid rgba(76, 175, 80, 0.3);
        transform: none !important;
        visibility: visible !important;
    }
    
    section[data-testid="stSidebar"] .block-container {
        padding-top: 2rem !important;
    }
    
    .stDataFrame {
        font-size: 0.85rem !important;
        border-radius: 8px;
    }
    
    /* Header Styles */
    .app-header {
        font-size: 2.2rem;
        font-weight: 900;
        color: #4caf50;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
        letter-spacing: 1px;
    }
    
    .app-subtitle {
        font-size: 1rem;
        color: #90caf9;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 300;
    }
    
    .content-header {
        font-size: 1.1rem;
        font-weight: 800;
        color: #ffd54f;
        border-bottom: 3px solid #4caf50;
        padding-bottom: 8px;
        padding-left: 0px;
        margin: 1rem 0 0.5rem 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Button Styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #4caf50 0%, #66bb6a 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 0.6rem 0 !important;
        font-size: 1rem !important;
        box-shadow: 0 4px 8px rgba(76, 175, 80, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #66bb6a 0%, #81c784 100%) !important;
        box-shadow: 0 6px 16px rgba(76, 175, 80, 0.5);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# LOAD MODELS AT STARTUP
# ═══════════════════════════════════════════════════════════════
loaded_models, scaler = load_all_models()
n_loaded = sum(1 for v in loaded_models.values() if v is not None)


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<p class="app-header">🔐 Security Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="app-subtitle">Machine Learning Project | BITS Pilani M.Tech</p>', unsafe_allow_html=True)
    st.markdown("---")

    # Download test_data.csv button
    if os.path.exists(TEST_DATA_CSV):
        with open(TEST_DATA_CSV, "rb") as f:
            st.download_button(
                "📥 Get Sample Test Data",
                f,
                "test_data.csv",
                "text/csv",
                use_container_width=True,
            )

    # File uploader
    uploaded_dataset = st.file_uploader("📊 Select CSV Dataset", type=["csv"])

    # Model selector
    selected_algorithm = st.selectbox(
        "⚙️ Choose ML Model",
        list(MODEL_REGISTRY.keys()),
    )

    run_clicked = st.button("▶️ Run Analysis", use_container_width=True)

    st.markdown("---")

# ═══════════════════════════════════════════════════════════════
# MAIN AREA – HEADER
# ═══════════════════════════════════════════════════════════════
st.markdown(
    '<p class="app-header" style="text-align:left;">📈 ML Model Performance Dashboard</p>',
    unsafe_allow_html=True,
)
if n_loaded == len(MODEL_REGISTRY):
    st.success(f"✓ Successfully loaded {n_loaded} ML models from ./model/ directory")
elif n_loaded > 0:
    st.warning(f"⚠ Partial Load: {n_loaded}/{len(MODEL_REGISTRY)} models available from ./model/")
else:
    st.error("⚠ Models not found. Execute train_all_models_offline.py to generate trained models.")


# ═══════════════════════════════════════════════════════════════
# RENDER HELPERS
# ═══════════════════════════════════════════════════════════════
def render_single_model(metrics, y_true, y_pred, model_name):
    """Display metrics, confusion matrix, and classification report for one model."""
    st.markdown(f'<p class="content-header">🎯 Results: {model_name}</p>', unsafe_allow_html=True)
    cols = st.columns(6)
    for col, (label, key) in zip(cols, [
        ("Accuracy", "Accuracy"), ("AUC", "AUC"), ("Precision", "Precision"),
        ("Recall", "Recall"), ("F1 Score", "F1"), ("MCC", "MCC"),
    ]):
        col.metric(label, f"{metrics[key]:.4f}")

    left_col, right_col = st.columns(2)

    with left_col:
        st.markdown('<p class="content-header">📋 Error Matrix</p>', unsafe_allow_html=True)
        cm = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(cm, index=["Legit", "Phish"], columns=["Pred Legit", "Pred Phish"])
        st.dataframe(cm_df, use_container_width=True, height=120)

    with right_col:
        st.markdown('<p class="content-header">📊 Detailed Metrics</p>', unsafe_allow_html=True)
        cr = pd.DataFrame(
            classification_report(
                y_true, y_pred,
                target_names=["Legitimate", "Phishing"],
                output_dict=True,
            )
        ).transpose().round(4)
        st.dataframe(cr, use_container_width=True, height=180)


# ═══════════════════════════════════════════════════════════════
# EVALUATE SINGLE MODEL
# ═══════════════════════════════════════════════════════════════
if run_clicked:
    if uploaded_dataset is None:
        st.error("❗ No dataset uploaded. Please select a CSV file to proceed.")
    elif loaded_models.get(selected_algorithm) is None:
        st.error(f"❗ '{selected_algorithm}' model unavailable. Please train the models first.")
    else:
        X_test, y_test = parse_uploaded_csv(uploaded_dataset)
        needs_scaling = MODEL_REGISTRY[selected_algorithm]["needs_scaling"]
        model = loaded_models[selected_algorithm]

        with st.spinner(f"⚙️ Analyzing data with {selected_algorithm} algorithm..."):
            y_pred, y_prob = predict_with_model(model, X_test, needs_scaling, scaler)
            metrics = compute_metrics(y_test, y_pred, y_prob)

        render_single_model(metrics, y_test, y_pred, selected_algorithm)


# ═══════════════════════════════════════════════════════════════
# COMPARISON TABLE (always visible, loaded from pre-computed CSV)
# ═══════════════════════════════════════════════════════════════
st.markdown('<p class="content-header">🔬 Comprehensive Model Comparison</p>', unsafe_allow_html=True)

if os.path.exists(COMPARISON_CSV):
    cmp = pd.read_csv(COMPARISON_CSV)
    numeric_cols = [c for c in cmp.columns if c != "Model"]
    st.dataframe(
        cmp.style
            .format({c: "{:.4f}" for c in numeric_cols})
            .background_gradient(cmap="YlGn", subset=numeric_cols),
        use_container_width=True,
        height=260,
    )
else:
    st.info("📂 Comparison data not available. Execute train_all_models_offline.py to generate comparison results.")
