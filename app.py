"""Streamlit UI — Twitter Spam / Genuine Account Classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_prep import FEATURE_COLUMNS, engineer_features

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "result"
MODELS = ROOT / "models"
DATA = ROOT / "data"
CONFIDENCE_THRESHOLD = 0.70

FEATURE_GUIDE = {
    "statuses_count": "Total tweets / posts published by the account.",
    "followers_count": "Number of accounts following this profile.",
    "friends_count": "Number of accounts this profile follows.",
    "favourites_count": "Total likes given by the account.",
    "listed_count": "How many public lists include this account.",
    "default_profile": "1 if the account still uses Twitter’s default theme.",
    "default_profile_image": "1 if the account still uses the default avatar.",
    "geo_enabled": "1 if location tagging is enabled.",
    "profile_use_background_image": "1 if a custom background image is used.",
    "profile_background_tile": "1 if the background image is tiled.",
    "protected": "1 if tweets are private / protected.",
    "verified": "1 if the account is verified.",
    "has_url": "1 if a website URL is present on the profile.",
    "has_description": "1 if the bio / description is non-empty.",
    "has_location": "1 if a location field is filled.",
    "name_length": "Character length of the display name.",
    "screen_name_length": "Character length of the @handle.",
    "description_length": "Character length of the bio text.",
    "followers_friends_ratio": "followers / (friends + 1). High for popular genuine accounts.",
    "friends_followers_ratio": "friends / (followers + 1). Often high for follow-spam bots.",
    "favourites_statuses_ratio": "favourites / (statuses + 1). Like vs post behaviour.",
    "listed_followers_ratio": "listed / (followers + 1). List visibility relative to audience.",
}

METRIC_GUIDE = {
    "accuracy": "Share of all predictions that are correct.",
    "precision": "Of accounts predicted as Spam, how many truly are Spam.",
    "recall": "Of all true Spam accounts, how many the model found.",
    "f1": "Balance of precision and recall (primary ranking metric).",
    "roc_auc": "How well spam probabilities rank Spam above Genuine.",
}

st.set_page_config(
    page_title="Spam Account Detector",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)


def is_dark_mode() -> bool:
    return st.session_state.get("ui_theme", "Light") == "Dark"


def chart_theme() -> dict:
    """Plotly layout colors for the active UI theme."""
    if is_dark_mode():
        return {
            "template": "plotly_dark",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "#1a2422",
            "font_color": "#e7eeeb",
            "title_font_color": "#e7eeeb",
        }
    return {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#ffffff",
        "font_color": "#0f1c1a",
        "title_font_color": "#0f1c1a",
    }


def apply_theme():
    dark = is_dark_mode()
    if dark:
        vars_block = """
        :root {
            --ink: #e7eeeb;
            --muted: #9aaba5;
            --line: rgba(231, 238, 235, 0.12);
            --panel: #1a2422;
            --teal: #3dbaa3;
            --teal-soft: rgba(61, 186, 163, 0.16);
            --coral: #e0a15a;
            --coral-soft: rgba(224, 161, 90, 0.16);
            --danger: #f0a58a;
            --ok: #3dbaa3;
            --bg: #0f1614;
            --app-bg: linear-gradient(180deg, #0f1614 0%, #121b19 45%, #15201d 100%);
            --soft-panel: #15201d;
            --verdict-ok-bg: rgba(61, 186, 163, 0.12);
            --verdict-ok-border: rgba(61, 186, 163, 0.35);
            --verdict-spam-bg: rgba(224, 161, 90, 0.12);
            --verdict-spam-border: rgba(224, 161, 90, 0.35);
        }
        """
        streamlit_extra = """
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp label, .stApp .stCaption, .stApp small {
            color: var(--ink) !important;
        }
        div[data-testid="stDataFrame"],
        div[data-testid="stTable"] {
            background: var(--panel) !important;
        }
        .stTextInput input, .stNumberInput input, .stTextArea textarea,
        [data-baseweb="select"] > div, .stSelectbox div[data-baseweb="select"] > div {
            background-color: #15201d !important;
            color: #e7eeeb !important;
            border-color: rgba(231,238,235,0.16) !important;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 0.35rem; }
        .stTabs [data-baseweb="tab"] {
            background: #15201d !important;
            color: #e7eeeb !important;
            border-radius: 8px 8px 0 0 !important;
        }
        .stExpander {
            background: var(--panel) !important;
            border: 1px solid var(--line) !important;
            border-radius: 10px !important;
        }
        """
    else:
        vars_block = """
        :root {
            --ink: #0f1c1a;
            --muted: #5a635f;
            --line: rgba(15, 28, 26, 0.12);
            --panel: #ffffff;
            --teal: #0f6b5c;
            --teal-soft: #e6f3ef;
            --coral: #b45309;
            --coral-soft: #fff4e8;
            --danger: #9f2d00;
            --ok: #0f6b5c;
            --bg: #eef2ef;
            --app-bg: linear-gradient(180deg, #e8eeea 0%, #eef2ef 35%, #f3f5f2 100%);
            --soft-panel: #f7faf8;
            --verdict-ok-bg: #eef8f4;
            --verdict-ok-border: rgba(15, 107, 92, 0.28);
            --verdict-spam-bg: #fff5ef;
            --verdict-spam-border: rgba(159, 45, 0, 0.22);
        }
        """
        streamlit_extra = ""

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
        {vars_block}

        html, body, [class*="css"], .stApp {{
            color: var(--ink) !important;
            font-family: 'IBM Plex Sans', sans-serif !important;
        }}
        h1, h2, h3, h4, .brand-title {{
            font-family: 'Source Serif 4', Georgia, serif !important;
            color: var(--ink) !important;
            letter-spacing: -0.02em;
            font-weight: 700 !important;
        }}
        .stApp {{
            background: var(--app-bg) !important;
        }}
        [data-testid="stSidebar"] {{
            background: #0f1c1a !important;
            border-right: 1px solid rgba(255,255,255,0.06);
        }}
        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 0.75rem;
        }}
        [data-testid="stSidebar"] * {{ color: #edf3f0 !important; }}
        [data-testid="stSidebar"] .stRadio label {{
            padding: 0.55rem 0.7rem !important;
            border-radius: 8px !important;
            margin-bottom: 0.2rem !important;
            border: 1px solid transparent !important;
            background: rgba(255,255,255,0.03) !important;
        }}
        [data-testid="stSidebar"] .stRadio label:hover {{
            background: rgba(255,255,255,0.07) !important;
            border-color: rgba(255,255,255,0.08) !important;
        }}
        [data-testid="stSidebar"] [data-baseweb="radio"] > div {{
            gap: 0.35rem !important;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: rgba(255,255,255,0.12) !important;
            margin: 0.85rem 0 !important;
        }}
        [data-testid="stSidebar"] code,
        [data-testid="stSidebar"] .stMarkdown code,
        [data-testid="stSidebar"] span[kind] {{
            background: transparent !important;
            border: none !important;
            color: #9fd5c6 !important;
            padding: 0 !important;
            box-shadow: none !important;
        }}
        .sidebar-brand {{
            padding: 0.35rem 0.15rem 0.85rem 0.15rem;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 0.85rem;
        }}
        .sidebar-brand .eyebrow {{
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #7eb8a8 !important;
            margin: 0 0 0.35rem 0;
        }}
        .sidebar-brand h2 {{
            font-family: 'Source Serif 4', Georgia, serif !important;
            font-size: 1.35rem !important;
            margin: 0 0 0.3rem 0 !important;
            color: #ffffff !important;
            line-height: 1.25 !important;
        }}
        .sidebar-brand p {{
            margin: 0;
            font-size: 0.84rem;
            color: #b7c4bf !important;
            line-height: 1.45;
        }}
        .sidebar-meta {{
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 10px;
            padding: 0.85rem 0.9rem;
            margin: 0.75rem 0 0.5rem 0;
        }}
        .sidebar-meta .meta-label {{
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #7eb8a8 !important;
            margin: 0 0 0.45rem 0;
        }}
        .sidebar-meta .meta-row {{
            display: flex;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.38rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.08);
            font-size: 0.86rem;
        }}
        .sidebar-meta .meta-row:last-child {{ border-bottom: none; }}
        .sidebar-meta .meta-row span {{ color: #a8b5b0 !important; }}
        .sidebar-meta .meta-row b {{ color: #ffffff !important; font-weight: 600; }}
        .sidebar-note {{
            font-size: 0.8rem;
            color: #9aa8a3 !important;
            line-height: 1.45;
            margin: 0.35rem 0 0 0;
            padding: 0 0.15rem;
        }}
        .sidebar-nav-label {{
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #7eb8a8 !important;
            margin: 0 0 0.45rem 0.15rem;
        }}
        div[data-testid="stMetric"] {{
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {{
            color: var(--ink) !important;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            font-size: 1.35rem !important;
            font-weight: 700 !important;
        }}
        .panel {{
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }}
        .panel-title {{
            margin: 0 0 0.35rem 0;
            font-size: 1.35rem;
        }}
        .muted {{ color: var(--muted) !important; line-height: 1.55; }}
        .chip {{
            display: inline-block;
            background: var(--teal-soft);
            color: var(--teal);
            border: 1px solid rgba(15, 107, 92, 0.18);
            border-radius: 6px;
            padding: 0.18rem 0.55rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-bottom: 0.25rem;
            letter-spacing: 0.01em;
        }}
        .chip-warn {{
            background: var(--coral-soft);
            color: var(--coral);
            border-color: rgba(180, 83, 9, 0.2);
        }}
        .section-kicker {{
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--teal);
            margin: 0 0 0.35rem 0;
        }}
        .verdict-ok {{
            background: var(--verdict-ok-bg);
            border: 1px solid var(--verdict-ok-border);
            border-left: 5px solid var(--ok);
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin: 0.75rem 0 1rem 0;
        }}
        .verdict-spam {{
            background: var(--verdict-spam-bg);
            border: 1px solid var(--verdict-spam-border);
            border-left: 5px solid var(--danger);
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin: 0.75rem 0 1rem 0;
        }}
        .explain-box {{
            background: var(--soft-panel);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin: 0.6rem 0 1rem 0;
            color: var(--muted);
            font-size: 0.95rem;
            line-height: 1.55;
        }}
        .step-row {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.75rem;
            margin: 0.85rem 0 0.25rem 0;
        }}
        .step-card {{
            background: var(--soft-panel);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 0.85rem 0.9rem;
        }}
        .step-num {{
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--teal);
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }}
        .step-card strong {{ display: block; margin: 0.25rem 0 0.2rem 0; color: var(--ink); }}
        .step-card span {{ color: var(--muted); font-size: 0.86rem; line-height: 1.4; }}
        .kv {{
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.45rem 0;
            border-bottom: 1px solid var(--line);
            font-size: 0.92rem;
        }}
        .kv:last-child {{ border-bottom: none; }}
        .kv span {{ color: var(--muted); }}
        .kv b {{ color: var(--ink); }}
        .form-section-label {{
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: var(--teal);
            margin: 0.85rem 0 0.35rem 0;
        }}
        div[data-testid="stHorizontalBlock"] {{ gap: 0.75rem; }}
        {streamlit_extra}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifact():
    path = MODELS / "spam_classifier.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_comparison():
    path = RESULT / "classifier_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    meta = RESULT / "training_metadata.json"
    if meta.exists():
        data = json.loads(meta.read_text(encoding="utf-8"))
        return pd.DataFrame(data.get("comparison", []))
    return None


@st.cache_data
def load_dataset_preview():
    users = DATA / "users.csv"
    fusers = DATA / "fusers.csv"
    if not users.exists() or not fusers.exists():
        return None
    genuine = pd.read_csv(users)
    spam = pd.read_csv(fusers)
    genuine["account_type"] = "Genuine"
    spam["account_type"] = "Spam"
    cols = [
        c
        for c in [
            "screen_name",
            "statuses_count",
            "followers_count",
            "friends_count",
            "favourites_count",
            "listed_count",
            "account_type",
        ]
        if c in genuine.columns
    ]
    return pd.concat([genuine[cols], spam[cols]], ignore_index=True)


@st.cache_data
def load_shap_table():
    path = RESULT / "shap" / "shap_feature_importance.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def require_model():
    artifact = load_artifact()
    if artifact is None:
        st.warning(
            "Models not found. Open **2 · Compare classifiers** and click **Start training**, "
            "or run `python train_pipeline.py`."
        )
        return None
    return artifact


def page_header(kicker: str, title: str, blurb: str):
    st.markdown(
        f"""
        <div class="panel">
            <p class="section-kicker">{kicker}</p>
            <h1 class="panel-title">{title}</h1>
            <p class="muted" style="margin:0;max-width:58rem;">{blurb}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def row_from_inputs(values: dict) -> pd.DataFrame:
    raw = pd.DataFrame([values])
    eng = engineer_features(raw)
    for col in FEATURE_COLUMNS:
        if col not in eng.columns:
            eng[col] = 0
    return eng[FEATURE_COLUMNS].astype(float)


def predict_account(artifact, X_row: pd.DataFrame, model_name: str | None = None):
    models = artifact.get("all_models") or {}
    if model_name and model_name in models:
        model = models[model_name]
        used = model_name
    else:
        model = artifact["model"]
        used = artifact["best_model_name"]

    proba = model.predict_proba(X_row)[0]
    spam_prob = float(proba[1])
    genuine_prob = float(proba[0])
    pred_label = int(spam_prob >= 0.5)
    confidence = max(spam_prob, genuine_prob)
    return {
        "model_used": used,
        "account_type": "Spam" if pred_label == 1 else "Genuine",
        "spam_probability": spam_prob,
        "genuine_probability": genuine_prob,
        "confidence": confidence,
        "reliable": confidence >= CONFIDENCE_THRESHOLD,
        "threshold": CONFIDENCE_THRESHOLD,
        "features": X_row.iloc[0].to_dict(),
    }


def _accuracy_lookup(artifact) -> dict[str, float]:
    """Map model name → test accuracy from training comparison."""
    rows = artifact.get("comparison") or []
    if not rows:
        comparison = load_comparison()
        if comparison is not None and not comparison.empty:
            rows = comparison.to_dict(orient="records")
    return {r["model"]: float(r.get("accuracy", 0.0)) for r in rows if "model" in r}


def predict_all_models(artifact, X_row: pd.DataFrame) -> dict:
    """Score the input with every trained model; pick the highest test-accuracy model."""
    models = artifact.get("all_models") or {}
    if not models:
        single = predict_account(artifact, X_row)
        single["all_results"] = pd.DataFrame(
            [
                {
                    "model": single["model_used"],
                    "prediction": single["account_type"],
                    "genuine_probability": single["genuine_probability"],
                    "spam_probability": single["spam_probability"],
                    "confidence": single["confidence"],
                    "test_accuracy": 0.0,
                    "selected": True,
                }
            ]
        )
        single["selection_reason"] = "Only one model available."
        inf_df, inf_method, inf_model = local_feature_influence(
            artifact, X_row, single["model_used"]
        )
        single["feature_influence"] = inf_df
        single["influence_method"] = inf_method
        single["influence_model"] = inf_model
        return single

    acc_map = _accuracy_lookup(artifact)
    rows = []
    for name in models:
        one = predict_account(artifact, X_row, name)
        rows.append(
            {
                "model": name,
                "prediction": one["account_type"],
                "genuine_probability": one["genuine_probability"],
                "spam_probability": one["spam_probability"],
                "confidence": one["confidence"],
                "test_accuracy": acc_map.get(name, 0.0),
            }
        )

    table = pd.DataFrame(rows).sort_values(
        ["test_accuracy", "confidence"], ascending=[False, False]
    ).reset_index(drop=True)
    winner_name = table.iloc[0]["model"]
    table["selected"] = table["model"] == winner_name

    best = predict_account(artifact, X_row, winner_name)
    best["all_results"] = table
    best["selection_reason"] = (
        f"Input was scored by all {len(table)} models. "
        f"Showing {winner_name} because it has the highest test accuracy "
        f"({table.iloc[0]['test_accuracy']*100:.2f}%)."
    )
    spam_votes = int((table["prediction"] == "Spam").sum())
    genuine_votes = int((table["prediction"] == "Genuine").sum())
    best["vote_summary"] = {
        "spam": spam_votes,
        "genuine": genuine_votes,
        "total": len(table),
    }
    inf_df, inf_method, inf_model = local_feature_influence(artifact, X_row, winner_name)
    best["feature_influence"] = inf_df
    best["influence_method"] = inf_method
    best["influence_model"] = inf_model
    return best


@st.cache_data
def _background_sample(n: int = 40) -> pd.DataFrame | None:
    """Small engineered background set for SHAP on non-tree models."""
    users = DATA / "users.csv"
    fusers = DATA / "fusers.csv"
    if not users.exists() or not fusers.exists():
        return None
    genuine = engineer_features(pd.read_csv(users).sample(n=min(n // 2, 20), random_state=42))
    spam = engineer_features(pd.read_csv(fusers).sample(n=min(n // 2, 20), random_state=42))
    frame = pd.concat([genuine, spam], ignore_index=True)
    for col in FEATURE_COLUMNS:
        if col not in frame.columns:
            frame[col] = 0
    return frame[FEATURE_COLUMNS].astype(float)


def local_feature_influence(
    artifact,
    X_row: pd.DataFrame,
    model_name: str,
) -> tuple[pd.DataFrame, str, str]:
    """Per-input feature influence with percentages for the selected model.

    Influence % = |contribution| / sum(|contribution|) * 100
    Positive contribution pushes toward Spam; negative toward Genuine.
    """
    import shap

    models = artifact.get("all_models") or {}
    model = models.get(model_name) or artifact.get("model")
    feature_cols = list(artifact.get("feature_columns") or FEATURE_COLUMNS)
    X = X_row[feature_cols].astype(float)

    shap_values = None
    method = "local SHAP"

    tree_names = {"LightGBM", "XGBoost", "Random Forest", "Gradient Boosting"}
    try:
        if model_name in tree_names:
            explainer = shap.TreeExplainer(model)
            raw = explainer.shap_values(X)
            if isinstance(raw, list):
                shap_values = np.asarray(raw[1] if len(raw) > 1 else raw[0])[0]
            else:
                arr = np.asarray(raw)
                if arr.ndim == 3:
                    shap_values = arr[0, :, 1]
                elif arr.ndim == 2:
                    shap_values = arr[0]
                else:
                    shap_values = arr
        else:
            background = _background_sample(40)
            if background is not None and len(background) >= 5:
                explainer = shap.Explainer(
                    model.predict_proba,
                    background.sample(min(30, len(background)), random_state=42),
                )
                explanation = explainer(X)
                vals = explanation.values
                if getattr(vals, "ndim", 1) == 3:
                    shap_values = np.asarray(vals[0, :, 1])
                else:
                    shap_values = np.asarray(vals[0])
    except Exception:
        shap_values = None

    # Fallback: global SHAP shares (still shown as influence %)
    if shap_values is None or len(np.asarray(shap_values).ravel()) != len(feature_cols):
        method = "global SHAP share (approx.)"
        global_df = load_shap_table()
        if global_df is not None and not global_df.empty:
            gmap = dict(zip(global_df["feature"], global_df["mean_abs_shap"]))
            shap_values = np.array([float(gmap.get(c, 0.0)) for c in feature_cols])
        else:
            # Last resort: equal share
            shap_values = np.ones(len(feature_cols), dtype=float)
            method = "equal share (no SHAP available)"

    shap_values = np.asarray(shap_values, dtype=float).ravel()
    abs_vals = np.abs(shap_values)
    total = float(abs_vals.sum())
    if total <= 0:
        pct = np.zeros_like(abs_vals)
    else:
        pct = abs_vals / total * 100.0

    rows = []
    for feat, val, contrib, influence in zip(
        feature_cols, X.iloc[0].tolist(), shap_values, pct
    ):
        if method.startswith("global") or method.startswith("equal"):
            direction = "—"
        else:
            direction = "→ Spam" if contrib > 0 else ("→ Genuine" if contrib < 0 else "neutral")
        rows.append(
            {
                "feature": feat,
                "value": float(val),
                "contribution": float(contrib),
                "influence_%": float(influence),
                "pushes_toward": direction,
                "meaning": FEATURE_GUIDE.get(feat, "—"),
            }
        )

    out = pd.DataFrame(rows).sort_values("influence_%", ascending=False).reset_index(drop=True)
    return out, method, model_name


def clear_model_caches():
    load_artifact.clear()
    load_comparison.clear()
    load_shap_table.clear()
    _background_sample.clear()


def run_training_in_ui():
    """Train all classifiers and stream accuracy into the Streamlit page."""
    from src.data_prep import load_dataset, prepare_xy
    from src.eda import run_eda
    from src.train_models import train_and_compare

    status = st.empty()
    progress = st.progress(0.0)
    live_box = st.empty()
    live_rows: list[dict] = []

    def on_progress(event: str, payload: dict):
        if event == "start":
            status.info(
                f"Training started · {payload['n_train']} train / "
                f"{payload['n_test']} test rows · {payload['total']} models"
            )
            progress.progress(0.02)
        elif event == "phase":
            status.info(payload.get("phase", "Working…"))
        elif event == "model":
            m = payload["metrics"]
            live_rows.append(
                {
                    "model": payload["name"],
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                }
            )
            live_df = pd.DataFrame(live_rows).sort_values("accuracy", ascending=False)
            live_box.dataframe(
                live_df.style.format(
                    {
                        "accuracy": "{:.4f}",
                        "precision": "{:.4f}",
                        "recall": "{:.4f}",
                        "f1": "{:.4f}",
                        "roc_auc": "{:.4f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            progress.progress(min(0.85, payload["index"] / payload["total"] * 0.85))
            status.success(
                f"Finished {payload['name']}: accuracy = {m['accuracy']*100:.2f}% "
                f"| F1 = {m['f1']:.4f}  ({payload['index']}/{payload['total']})"
            )
        elif event == "done":
            progress.progress(1.0)
            status.success(
                f"Training complete. Best by F1: {payload['best_model_name']} · "
                f"Best by accuracy: {payload['best_by_accuracy']}"
            )

    status.info("Loading dataset & running EDA…")
    full_df, labeled, feature_cols = load_dataset(DATA)
    run_eda(full_df, feature_cols, RESULT)
    X, y = prepare_xy(labeled, feature_cols)
    outcome = train_and_compare(
        X, y, feature_cols, RESULT, MODELS, progress_callback=on_progress
    )
    clear_model_caches()
    return outcome


def comparison_figure(comparison: pd.DataFrame):
    metrics = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc"] if c in comparison.columns]
    melt = comparison.melt(id_vars="model", value_vars=metrics, var_name="metric", value_name="score")
    fig = px.bar(
        melt,
        x="model",
        y="score",
        color="metric",
        barmode="group",
        title="Classifier performance across metrics",
        color_discrete_sequence=["#0f6b5c", "#1f3d38", "#b45309", "#c4a35a", "#2a9d8f"],
    )
    fig.add_hline(
        y=CONFIDENCE_THRESHOLD,
        line_dash="dash",
        line_color="#9a3412",
        annotation_text="70% confidence line",
        annotation_position="top left",
    )
    ymin = max(0.0, float(melt["score"].min()) - 0.08)
    fig.update_layout(
        **chart_theme(),
        height=460,
        yaxis_range=[ymin, 1.05],
        legend_title_text="Metric",
        margin=dict(l=20, r=20, t=50, b=40),
        xaxis_tickangle=-18,
    )
    return fig


def f1_ranking_figure(comparison: pd.DataFrame):
    rank = comparison.sort_values("f1", ascending=True)
    colors = ["#b45309" if m == "Isolation Forest" else "#0f6b5c" for m in rank["model"]]
    fig = go.Figure(
        go.Bar(
            x=rank["f1"],
            y=rank["model"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in rank["f1"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        **chart_theme(),
        title="Ranked by F1 score (higher is better)",
        height=420,
        xaxis_range=[0, 1.12],
        margin=dict(l=20, r=40, t=50, b=30),
    )
    return fig


def page_home():
    artifact = load_artifact()
    comparison = load_comparison()
    preview = load_dataset_preview()
    best = artifact["best_model_name"] if artifact else "Not trained"

    st.markdown(
        """
        <div class="panel">
            <span class="chip">Genuine vs Spam</span>
            <span class="chip">22 profile features</span>
            <span class="chip chip-warn">70% confidence gate</span>
            <h1 class="brand-title" style="margin:0.7rem 0 0.4rem 0;font-size:2.1rem;">
                Spam Account Detector
            </h1>
            <p class="muted" style="margin:0;max-width:52rem;">
              Detect fake or spam Twitter / X profiles from account metadata.
              Use the sidebar to analyse features, compare trained classifiers,
              predict a new profile, and inspect feature importance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    if preview is not None:
        c1.metric("Total accounts", f"{len(preview):,}")
        c2.metric("Genuine", f"{(preview.account_type == 'Genuine').sum():,}")
        c3.metric("Spam", f"{(preview.account_type == 'Spam').sum():,}")
    else:
        c1.metric("Total accounts", "—")
        c2.metric("Genuine", "—")
        c3.metric("Spam", "—")
    c4.metric("Best classifier", best)

    st.markdown(
        """
        <div class="step-row">
            <div class="step-card">
                <div class="step-num">01</div>
                <strong>Analyse features</strong>
                <span>Explore class balance, distributions, and engineered ratios.</span>
            </div>
            <div class="step-card">
                <div class="step-num">02</div>
                <strong>Compare classifiers</strong>
                <span>Train in the UI and watch accuracy appear for each model.</span>
            </div>
            <div class="step-card">
                <div class="step-num">03</div>
                <strong>Predict account type</strong>
                <span>Score every model; show the highest-accuracy verdict.</span>
            </div>
            <div class="step-card">
                <div class="step-num">04</div>
                <strong>Feature importance</strong>
                <span>See which signals drive Genuine vs Spam decisions.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if artifact is None:
        st.warning("Models not found. Run: `python train_pipeline.py`")
        return

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Dataset snapshot")
        st.caption("Random sample of labelled accounts used for training.")
        if preview is not None:
            st.dataframe(
                preview.sample(min(10, len(preview)), random_state=7),
                use_container_width=True,
                hide_index=True,
            )
    with right:
        st.markdown("#### How results are judged")
        st.markdown(
            """
            <div class="explain-box">
              <div class="kv"><span>Decision rule</span><b>Spam if P(Spam) ≥ 50%</b></div>
              <div class="kv"><span>Confidence</span><b>max(P(Genuine), P(Spam))</b></div>
              <div class="kv"><span>Reliable call</span><b>Confidence ≥ 70%</b></div>
              <div class="kv"><span>Best model rule</span><b>Highest F1 on test set</b></div>
              <div class="kv"><span>Current best</span><b>{best}</b></div>
            </div>
            """.format(best=best),
            unsafe_allow_html=True,
        )
        if comparison is not None and not comparison.empty:
            top = comparison.sort_values("f1", ascending=False).iloc[0]
            st.success(
                f"**{top['model']}** leads with F1 = `{top['f1']:.4f}` "
                f"(accuracy `{top['accuracy']:.4f}`, ROC-AUC `{top['roc_auc']:.4f}`)."
            )


def page_analyse_features():
    page_header(
        "Module 01",
        "Analyse the features",
        "Understand the dataset, engineered signals, and how Genuine accounts differ from Spam "
        "before looking at model scores.",
    )

    eda_dir = RESULT / "eda"
    if not eda_dir.exists():
        st.warning("EDA outputs missing. Run `python train_pipeline.py` first.")
        return

    tab_overview, tab_charts, tab_dictionary = st.tabs(
        ["Dataset overview", "Visual analysis", "Feature dictionary"]
    )

    with tab_overview:
        summary = eda_dir / "eda_summary.txt"
        col_a, col_b = st.columns([1.1, 1])
        with col_a:
            st.markdown("#### What this dataset contains")
            st.markdown(
                """
                <div class="explain-box">
                  Genuine accounts come from <b>users.csv</b> (label 0).<br/>
                  Spam / fake accounts come from <b>fusers.csv</b> (label 1).<br/><br/>
                  Models use <b>22 engineered features</b> built from activity counts,
                  profile flags, text presence, and engagement ratios — not tweet text.
                </div>
                """,
                unsafe_allow_html=True,
            )
            if summary.exists():
                st.code(summary.read_text(encoding="utf-8"), language="text")
        with col_b:
            feat_summary = eda_dir / "feature_summary.csv"
            if feat_summary.exists():
                st.markdown("#### Numeric feature summary")
                st.caption("Mean / std / min / max for every model input feature.")
                st.dataframe(pd.read_csv(feat_summary), use_container_width=True)

    with tab_charts:
        st.markdown(
            """
            <div class="explain-box">
              Use these plots to spot class imbalance, skewed counts, and ratio patterns
              (for example high friends / low followers) that often separate Spam from Genuine.
            </div>
            """,
            unsafe_allow_html=True,
        )
        images = [
            ("class_distribution.png", "Class distribution", "Are Genuine and Spam roughly balanced?"),
            ("feature_boxplots.png", "Feature distributions by class", "Which numeric features shift between classes?"),
            ("binary_feature_rates.png", "Binary feature rates", "How often flags like verified / has_url appear in each class?"),
            ("followers_vs_friends.png", "Followers vs friends", "Engagement scatter (log scale) for visual separation."),
            ("correlation_heatmap.png", "Correlation heatmap", "Which features move together, and which relate to the label?"),
        ]
        for fname, title, note in images:
            path = eda_dir / fname
            if path.exists():
                st.markdown(f"#### {title}")
                st.caption(note)
                st.image(str(path), use_container_width=True)

    with tab_dictionary:
        st.markdown("#### All 22 features used by the model")
        rows = [{"feature": f, "meaning": FEATURE_GUIDE.get(f, "—")} for f in FEATURE_COLUMNS]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def page_compare_classifiers():
    page_header(
        "Module 02",
        "Train and compare multiple classifiers",
        "Train all models from the UI and watch accuracy appear as each classifier finishes. "
        "Results use an 80/20 stratified split.",
    )

    st.markdown("#### Train / retrain")
    st.markdown(
        """
        <div class="explain-box">
          Click <b>Start training</b> to fit every classifier. After each model is evaluated,
          its <b>test accuracy</b> (and other metrics) appear in the live table below.
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Start training", type="primary", use_container_width=True, key="run_train"):
        with st.spinner("Training classifiers… this can take a few minutes"):
            try:
                outcome = run_training_in_ui()
                st.success(
                    f"Saved artifacts. Best F1: **{outcome['best_model_name']}** · "
                    f"Best accuracy: **{outcome['best_by_accuracy']}**"
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Training failed: {exc}")
                return

    artifact = require_model()
    comparison = load_comparison()
    if comparison is None or comparison.empty:
        st.info("No comparison metrics yet. Click **Start training** above.")
        return

    ranked_acc = comparison.sort_values("accuracy", ascending=False).reset_index(drop=True)
    ranked = comparison.sort_values("f1", ascending=False).reset_index(drop=True)
    best_acc = ranked_acc.iloc[0]
    best = ranked.iloc[0]

    st.markdown("#### Latest training accuracies")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Best accuracy model", best_acc["model"])
    a2.metric("Best accuracy", f"{best_acc['accuracy']*100:.2f}%")
    a3.metric("Best F1 model", best["model"])
    a4.metric("Best F1", f"{best['f1']:.4f}")

    st.dataframe(
        ranked_acc[
            [c for c in ["model", "accuracy", "precision", "recall", "f1", "roc_auc"] if c in ranked_acc.columns]
        ].style.format(
            {c: "{:.4f}" for c in ["accuracy", "precision", "recall", "f1", "roc_auc"] if c in ranked_acc.columns}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        f"""
        <div class="explain-box">
          <b>How to read this page:</b> higher accuracy / F1 / ROC-AUC is better.
          For new profile predictions, the UI scores <b>all</b> models and displays the
          verdict from the highest-accuracy model
          (currently <b>{best_acc['model']}</b> at {best_acc['accuracy']*100:.2f}%).
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.35, 1])
    with left:
        st.plotly_chart(comparison_figure(ranked), use_container_width=True)
    with right:
        st.plotly_chart(f1_ranking_figure(ranked), use_container_width=True)

    st.markdown("#### Metric glossary")
    g1, g2, g3, g4, g5 = st.columns(5)
    for col, key in zip([g1, g2, g3, g4, g5], ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        col.markdown(
            f"""
            <div class="step-card">
              <div class="step-num">{key}</div>
              <span>{METRIC_GUIDE[key]}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Full comparison table")
    show_cols = [
        c
        for c in [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "confident_coverage",
            "confident_accuracy",
        ]
        if c in ranked.columns
    ]
    fmt = {c: "{:.4f}" for c in show_cols if c != "model"}
    st.dataframe(ranked[show_cols].style.format(fmt), use_container_width=True, hide_index=True)

    with st.expander("What do confident_coverage and confident_accuracy mean?"):
        st.markdown(
            f"""
            A prediction is **confident** when `max(P(Genuine), P(Spam)) ≥ {int(CONFIDENCE_THRESHOLD*100)}%`.

            - **confident_coverage** — fraction of test accounts that meet this gate  
            - **confident_accuracy** — accuracy only on those confident predictions  

            This matches the reliability badge shown on the Predict page.
            """
        )

    cmp_dir = RESULT / "model_comparison"
    with st.expander("Saved training plots"):
        for label, path in [
            ("Grouped metrics", cmp_dir / "classifier_comparison.png"),
            ("F1 ranking", cmp_dir / "model_f1_ranking.png"),
            ("All ROC curves", cmp_dir / "roc_all_models.png"),
        ]:
            if path.exists():
                st.markdown(f"**{label}**")
                st.image(str(path), use_container_width=True)

    reports = cmp_dir / "classification_reports.txt"
    if reports.exists():
        with st.expander("Per-model classification reports"):
            st.code(reports.read_text(encoding="utf-8"), language="text")

    if artifact:
        best_acc_name = artifact.get("best_by_accuracy") or best_acc["model"]
        st.caption(
            f"Saved artifact · best F1: **{artifact['best_model_name']}** · "
            f"best accuracy (used for new inputs): **{best_acc_name}**"
        )

def page_predict():
    page_header(
        "Module 03",
        "Predict account type",
        "Every new profile is scored by ALL trained classifiers. The UI then shows the verdict "
        "from the model with the highest test accuracy, plus a full all-model comparison for this input.",
    )

    artifact = require_model()
    if artifact is None:
        return

    comparison = load_comparison()
    if comparison is not None and not comparison.empty:
        top_acc = comparison.sort_values("accuracy", ascending=False).iloc[0]
        st.markdown(
            f"""
            <div class="explain-box">
              <div class="kv"><span>Decision cutoff</span><b>50% spam probability</b></div>
              <div class="kv"><span>Reliability gate</span><b>≥ {int(CONFIDENCE_THRESHOLD*100)}% confidence</b></div>
              <div class="kv"><span>Primary display model</span>
                <b>{top_acc['model']} (accuracy {top_acc['accuracy']*100:.2f}%)</b></div>
              <div class="kv"><span>Scoring mode</span><b>All models on every input</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab_manual, tab_sample, tab_upload = st.tabs(
        ["1 · New profile form", "2 · Dataset sample", "3 · Upload CSV"]
    )

    with tab_manual:
        st.markdown("#### Build a test profile")
        st.caption("Fill activity counts, profile flags, and identity text. Engineered ratios are computed automatically.")

        st.markdown('<p class="form-section-label">A. Activity counts</p>', unsafe_allow_html=True)
        a1, a2, a3, a4, a5 = st.columns(5)
        statuses_count = a1.number_input("Statuses (tweets)", min_value=0, value=120, step=1)
        followers_count = a2.number_input("Followers", min_value=0, value=85, step=1)
        friends_count = a3.number_input("Friends (following)", min_value=0, value=400, step=1)
        favourites_count = a4.number_input("Favourites (likes)", min_value=0, value=20, step=1)
        listed_count = a5.number_input("Listed count", min_value=0, value=0, step=1)

        st.markdown('<p class="form-section-label">B. Profile flags</p>', unsafe_allow_html=True)
        b1, b2, b3, b4 = st.columns(4)
        default_profile = int(b1.toggle("Default profile theme", value=True))
        default_profile_image = int(b2.toggle("Default avatar", value=False))
        geo_enabled = int(b3.toggle("Geo enabled", value=False))
        verified = int(b4.toggle("Verified", value=False))
        c1, c2, c3, c4 = st.columns(4)
        profile_use_background_image = int(c1.toggle("Custom background", value=True))
        profile_background_tile = int(c2.toggle("Background tiled", value=False))
        protected = int(c3.toggle("Protected account", value=False))
        has_url_toggle = c4.toggle("Has website URL", value=False)

        st.markdown('<p class="form-section-label">C. Identity text</p>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        name = d1.text_input("Display name", "John Doe")
        screen_name = d2.text_input("Screen name / handle", "johndoe99")
        e1, e2 = st.columns(2)
        location = e1.text_input("Location", "Mumbai")
        url = e2.text_input("Website URL", "https://example.com" if has_url_toggle else "")
        description = st.text_area("Bio / description", "Coffee, cricket, and code.", height=90)

        preview_values = {
            "statuses_count": statuses_count,
            "followers_count": followers_count,
            "friends_count": friends_count,
            "favourites_count": favourites_count,
            "listed_count": listed_count,
            "default_profile": default_profile,
            "default_profile_image": default_profile_image,
            "geo_enabled": geo_enabled,
            "profile_use_background_image": profile_use_background_image,
            "profile_background_tile": profile_background_tile,
            "protected": protected,
            "verified": verified,
            "name": name,
            "screen_name": screen_name,
            "description": description,
            "location": location,
            "url": url if url.strip() else np.nan,
        }
        X_preview = row_from_inputs(preview_values)

        with st.expander("Preview engineered features (auto-computed)", expanded=False):
            ratio_cols = [
                "has_url",
                "has_description",
                "has_location",
                "name_length",
                "screen_name_length",
                "description_length",
                "followers_friends_ratio",
                "friends_followers_ratio",
                "favourites_statuses_ratio",
                "listed_followers_ratio",
            ]
            st.dataframe(
                pd.DataFrame(
                    [{"feature": c, "value": float(X_preview.iloc[0][c])} for c in ratio_cols]
                ),
                use_container_width=True,
                hide_index=True,
            )

        classify = st.button(
            "Classify with all models",
            type="primary",
            use_container_width=True,
            key="manual_predict",
        )
        if classify:
            result = predict_all_models(artifact, X_preview)
            _render_prediction(result, X_preview)

    with tab_sample:
        st.markdown("#### Test against a known labelled account")
        preview = load_dataset_preview()
        if preview is None:
            st.info("Dataset files not found in data/.")
        else:
            if "sample_seed" not in st.session_state:
                st.session_state.sample_seed = 42
            s1, s2 = st.columns([3, 1])
            with s2:
                if st.button("Shuffle samples", use_container_width=True):
                    st.session_state.sample_seed = int(np.random.randint(0, 10_000))
            sample = preview.sample(30, random_state=st.session_state.sample_seed)
            with s1:
                idx = st.selectbox(
                    "Select account",
                    options=sample.index.tolist(),
                    format_func=lambda i: (
                        f"{sample.loc[i, 'screen_name']}  ·  true label: {sample.loc[i, 'account_type']}"
                    ),
                )
            st.dataframe(sample.loc[[idx]], use_container_width=True, hide_index=True)

            users = pd.read_csv(DATA / "users.csv")
            fusers = pd.read_csv(DATA / "fusers.csv")
            users["account_type"] = "Genuine"
            fusers["account_type"] = "Spam"
            full = pd.concat([users, fusers], ignore_index=True)
            match = full[full["screen_name"] == sample.loc[idx, "screen_name"]].head(1)

            if st.button(
                "Classify selected sample with all models",
                type="primary",
                key="sample_predict",
                use_container_width=True,
            ):
                if match.empty:
                    st.error("Could not resolve full profile row.")
                else:
                    eng = engineer_features(match)
                    X_row = eng[artifact["feature_columns"]].astype(float)
                    result = predict_all_models(artifact, X_row)
                    result["true_label"] = match.iloc[0]["account_type"]
                    _render_prediction(result, X_row)

    with tab_upload:
        st.markdown("#### Upload a CSV profile row")
        st.markdown(
            """
            <div class="explain-box">
              Expected columns include activity counts
              (<code>statuses_count</code>, <code>followers_count</code>, <code>friends_count</code>,
              <code>favourites_count</code>, <code>listed_count</code>) plus optional text fields
              (<code>name</code>, <code>screen_name</code>, <code>description</code>,
              <code>location</code>, <code>url</code>) and profile flags.
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded is not None:
            up_df = pd.read_csv(uploaded)
            st.dataframe(up_df.head(), use_container_width=True)
            row_i = st.number_input(
                "Row index to classify",
                min_value=0,
                max_value=max(0, len(up_df) - 1),
                value=0,
            )
            if st.button(
                "Classify uploaded row with all models",
                type="primary",
                key="upload_predict",
                use_container_width=True,
            ):
                eng = engineer_features(up_df.iloc[[row_i]])
                for col in artifact["feature_columns"]:
                    if col not in eng.columns:
                        eng[col] = 0
                X_row = eng[artifact["feature_columns"]].astype(float)
                result = predict_all_models(artifact, X_row)
                _render_prediction(result, X_row)


def _render_prediction(result: dict, X_row: pd.DataFrame | None = None):
    is_genuine = result["account_type"] == "Genuine"
    box_cls = "verdict-ok" if is_genuine else "verdict-spam"
    status = "RELIABLE (≥ 70% confidence)" if result["reliable"] else "UNCERTAIN (< 70% confidence)"
    true_bit = ""
    if "true_label" in result:
        match = "MATCH" if result["true_label"] == result["account_type"] else "MISMATCH"
        true_bit = (
            f"<div class='kv'><span>True label (dataset)</span>"
            f"<b>{result['true_label']} · {match}</b></div>"
        )

    why = (
        "The selected model assigns higher probability to Genuine, so the account is labelled Genuine."
        if is_genuine
        else "The selected model assigns higher probability to Spam, so the account is labelled Spam / Fake."
    )
    gate_note = (
        "Confidence clears the 70% gate, so this call can be treated as reliable."
        if result["reliable"]
        else "Confidence is below 70%. Treat this as uncertain and review the profile manually."
    )
    selection = result.get(
        "selection_reason",
        f"Result from {result['model_used']}.",
    )
    votes = result.get("vote_summary")
    vote_line = ""
    if votes:
        vote_line = (
            f"<div class='kv'><span>All-model votes</span>"
            f"<b>Genuine {votes['genuine']} · Spam {votes['spam']} "
            f"(of {votes['total']})</b></div>"
        )

    st.markdown("---")
    st.markdown("### Prediction result")
    st.markdown(
        f"""
        <div class="{box_cls}">
            <p class="section-kicker" style="margin:0 0 0.25rem 0;">Selected verdict (highest accuracy model)</p>
            <h2 style="margin:0;color:{'#0f6b5c' if is_genuine else '#9f2d00'};">
              {result['account_type']}
            </h2>
            <div class="kv"><span>Confidence</span><b>{result['confidence']*100:.2f}% · {status}</b></div>
            <div class="kv"><span>Model shown</span><b>{result['model_used']}</b></div>
            <div class="kv"><span>P(Genuine)</span><b>{result['genuine_probability']*100:.2f}%</b></div>
            <div class="kv"><span>P(Spam)</span><b>{result['spam_probability']*100:.2f}%</b></div>
            {vote_line}
            {true_bit}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="explain-box">
          <b>Why this model?</b><br/>
          {selection}<br/><br/>
          <b>What this means</b><br/>
          {why}<br/><br/>
          <b>Reliability</b><br/>
          {gate_note}<br/><br/>
          <b>How the decision was made</b><br/>
          Compare P(Spam) to 50%. If P(Spam) ≥ 50% → Spam, otherwise Genuine.
          Confidence is the larger of the two probabilities.
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_results = result.get("all_results")
    if isinstance(all_results, pd.DataFrame) and not all_results.empty:
        st.markdown("#### All models on this input")
        st.caption(
            "Every classifier scored the same profile. Rows are sorted by test accuracy "
            "(then confidence). The highlighted / top row is what the UI displays as the verdict."
        )
        view = all_results.copy()
        view["test_accuracy_%"] = (view["test_accuracy"] * 100).round(2)
        view["genuine_%"] = (view["genuine_probability"] * 100).round(2)
        view["spam_%"] = (view["spam_probability"] * 100).round(2)
        view["confidence_%"] = (view["confidence"] * 100).round(2)
        show = view[
            ["selected", "model", "prediction", "test_accuracy_%", "genuine_%", "spam_%", "confidence_%"]
        ].rename(
            columns={
                "selected": "shown",
                "test_accuracy_%": "test accuracy %",
                "genuine_%": "P(Genuine) %",
                "spam_%": "P(Spam) %",
                "confidence_%": "confidence %",
            }
        )
        st.dataframe(show, use_container_width=True, hide_index=True)

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="P(Genuine)",
                x=all_results["model"],
                y=all_results["genuine_probability"],
                marker_color="#0f6b5c",
            )
        )
        fig.add_trace(
            go.Bar(
                name="P(Spam)",
                x=all_results["model"],
                y=all_results["spam_probability"],
                marker_color="#b45309",
            )
        )
        fig.update_layout(
            barmode="group",
            **chart_theme(),
            title="Every model’s class probabilities for this profile",
            yaxis_title="Probability",
            yaxis_range=[0, 1.15],
            height=380,
            xaxis_tickangle=-20,
            margin=dict(l=20, r=20, t=50, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Genuine probability", f"{result['genuine_probability']*100:.2f}%")
    m2.metric("Spam probability", f"{result['spam_probability']*100:.2f}%")
    m3.metric("Confidence threshold", f"{int(result['threshold']*100)}%")

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Genuine", "Spam"],
                y=[result["genuine_probability"], result["spam_probability"]],
                marker_color=["#0f6b5c", "#b45309"],
                text=[
                    f"{result['genuine_probability']*100:.1f}%",
                    f"{result['spam_probability']*100:.1f}%",
                ],
                textposition="outside",
            )
        ]
    )
    fig.add_hline(y=CONFIDENCE_THRESHOLD, line_dash="dash", line_color="#9a3412")
    fig.update_layout(
        **chart_theme(),
        title=f"Selected model ({result['model_used']}) — class probabilities",
        yaxis_title="Probability",
        yaxis_range=[0, 1.15],
        height=340,
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    if not result["reliable"]:
        st.warning("Confidence is below 70%. Treat this prediction as uncertain.")

    influence = result.get("feature_influence")
    if isinstance(influence, pd.DataFrame) and not influence.empty:
        method = result.get("influence_method", "local SHAP")
        model_for_inf = result.get("influence_model", result["model_used"])
        st.markdown("#### Feature influence on this prediction")
        st.markdown(
            f"""
            <div class="explain-box">
              For model <b>{model_for_inf}</b>, each feature’s
              <b>influence %</b> is its share of total absolute contribution
              (|contribution| / sum(|contribution|) × 100). Percentages sum to 100%.<br/>
              Method: <b>{method}</b>. Positive contribution pushes toward
              <b>Spam</b>; negative toward <b>Genuine</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        top_n = influence.head(10)
        fig_inf = go.Figure(
            go.Bar(
                x=top_n["influence_%"],
                y=top_n["feature"],
                orientation="h",
                marker_color=[
                    "#b45309" if d == "→ Spam" else ("#0f6b5c" if d == "→ Genuine" else "#5a635f")
                    for d in top_n["pushes_toward"]
                ],
                text=[f"{v:.1f}%" for v in top_n["influence_%"]],
                textposition="outside",
            )
        )
        fig_inf.update_layout(
            **chart_theme(),
            title="Top feature influence % (this input)",
            xaxis_title="Influence on model output (%)",
            yaxis=dict(autorange="reversed"),
            height=420,
            margin=dict(l=20, r=60, t=50, b=30),
            xaxis_range=[0, max(15.0, float(top_n["influence_%"].max()) * 1.25)],
        )
        st.plotly_chart(fig_inf, use_container_width=True)

        # Compact top-5 cards
        st.markdown("##### Top drivers for this profile")
        cards = st.columns(min(5, len(influence)))
        for col, (_, row) in zip(cards, influence.head(5).iterrows()):
            col.markdown(
                f"""
                <div class="step-card">
                  <div class="step-num">{row['influence_%']:.1f}% influence</div>
                  <strong>{row['feature']}</strong>
                  <span>value {row['value']:.4g} · {row['pushes_toward']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        show_inf = influence.copy()
        show_inf["influence_%"] = show_inf["influence_%"].round(2)
        show_inf["contribution"] = show_inf["contribution"].round(4)
        show_inf["value"] = show_inf["value"].round(4)
        st.dataframe(
            show_inf[
                ["feature", "value", "influence_%", "pushes_toward", "contribution", "meaning"]
            ].rename(
                columns={
                    "influence_%": "influence %",
                    "pushes_toward": "pushes toward",
                    "contribution": "raw contribution",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "influence % = how much this feature affected the selected model’s output for this profile. "
            "Rows are sorted from strongest to weakest influence."
        )

    if X_row is not None:
        with st.expander("All feature values sent to the models"):
            feats = X_row.iloc[0]
            if isinstance(influence, pd.DataFrame) and not influence.empty:
                order = influence["feature"].tolist()
            else:
                shap_df = load_shap_table()
                order = list(feats.index)
                if shap_df is not None and not shap_df.empty:
                    order = [f for f in shap_df["feature"].tolist() if f in feats.index] + [
                        f for f in feats.index if f not in set(shap_df["feature"])
                    ]
            table = pd.DataFrame(
                {
                    "feature": order,
                    "value": [float(feats[f]) for f in order],
                    "meaning": [FEATURE_GUIDE.get(f, "—") for f in order],
                }
            )
            st.dataframe(table, use_container_width=True, hide_index=True)


def page_importance():
    page_header(
        "Module 04",
        "Display feature importance",
        "See which profile signals most influence Genuine vs Spam predictions, "
        "using tree-model importance and SHAP explanations.",
    )

    artifact = require_model()
    if artifact is None:
        return

    st.markdown(
        """
        <div class="explain-box">
          <b>How to read these charts</b><br/>
          • <b>Tree importance</b> — how often / strongly a feature is used for splits.<br/>
          • <b>SHAP bar</b> — average absolute impact on the model output.<br/>
          • <b>SHAP beeswarm</b> — each point is one account; colour shows feature value;
            position shows push toward Spam or Genuine.
        </div>
        """,
        unsafe_allow_html=True,
    )

    shap_df = load_shap_table()
    if shap_df is not None and not shap_df.empty:
        top = shap_df.head(5)
        st.markdown("#### Top drivers (SHAP)")
        cols = st.columns(min(5, len(top)))
        for col, (_, row) in zip(cols, top.iterrows()):
            feat = row["feature"]
            col.markdown(
                f"""
                <div class="step-card">
                  <div class="step-num">SHAP</div>
                  <strong>{feat}</strong>
                  <span>{FEATURE_GUIDE.get(feat, 'Influential feature')} · mean |impact| {row['mean_abs_shap']:.3f}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    left, right = st.columns(2)
    with left:
        imp_path = RESULT / "feature_importance.png"
        if imp_path.exists():
            st.markdown("#### Tree-model feature importance")
            st.caption("Averaged across Random Forest, XGBoost, LightGBM, Gradient Boosting.")
            st.image(str(imp_path), use_container_width=True)
    with right:
        shap_bar = RESULT / "shap" / "shap_bar.png"
        if shap_bar.exists():
            st.markdown("#### SHAP mean |impact|")
            st.caption("Higher bars = stronger average influence on predictions.")
            st.image(str(shap_bar), use_container_width=True)

    shap_sum = RESULT / "shap" / "shap_summary.png"
    if shap_sum.exists():
        st.markdown("#### SHAP summary (beeswarm)")
        st.caption("Red = high feature value, blue = low. Right pushes toward Spam for typical setups.")
        st.image(str(shap_sum), use_container_width=True)

    if shap_df is not None:
        st.markdown("#### SHAP importance table")
        view = shap_df.copy()
        view["meaning"] = view["feature"].map(lambda f: FEATURE_GUIDE.get(f, "—"))
        st.dataframe(view, use_container_width=True, hide_index=True)

    st.caption(f"Explainability generated for the preferred tree model family (best artifact: **{artifact['best_model_name']}**).")


def main():
    if "ui_theme" not in st.session_state:
        st.session_state.ui_theme = "Light"

    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <p class="eyebrow">Project workspace</p>
            <h2>Spam Account Detector</h2>
            <p>Twitter / X fake-profile classification</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<p class="sidebar-nav-label">Appearance</p>', unsafe_allow_html=True)
    theme_choice = st.sidebar.radio(
        "Theme",
        ["Light", "Dark"],
        horizontal=True,
        label_visibility="collapsed",
        key="ui_theme",
    )
    apply_theme()

    st.sidebar.markdown('<p class="sidebar-nav-label">Workflow</p>', unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Workflow",
        [
            "Home",
            "1 · Analyse features",
            "2 · Compare classifiers",
            "3 · Predict account type",
            "4 · Feature importance",
        ],
        label_visibility="collapsed",
        key="workflow_radio",
    )
    st.sidebar.markdown(
        f"""
        <div class="sidebar-meta">
            <p class="meta-label">Project info</p>
            <div class="meta-row"><span>Theme</span><b>{theme_choice} mode</b></div>
            <div class="meta-row"><span>Dataset</span><b>users.csv &amp; fusers.csv</b></div>
            <div class="meta-row"><span>Confidence gate</span><b>{int(CONFIDENCE_THRESHOLD * 100)}%</b></div>
            <div class="meta-row"><span>Models</span><b>8 classifiers</b></div>
        </div>
        <p class="sidebar-note">
            Train from page 2, or run train_pipeline.py in the terminal.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if page == "Home":
        page_home()
    elif page.startswith("1"):
        page_analyse_features()
    elif page.startswith("2"):
        page_compare_classifiers()
    elif page.startswith("3"):
        page_predict()
    else:
        page_importance()


if __name__ == "__main__":
    main()
