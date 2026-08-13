"""Model loading, prediction, and dataset helpers shared by API routes."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from api.config import (
    CONFIDENCE_THRESHOLD,
    DATA,
    FEATURE_GUIDE,
    MODELS,
    RESULT,
    TWITTER_BEARER_TOKEN,
)
from src.data_prep import FEATURE_COLUMNS, engineer_features


@lru_cache(maxsize=1)
def load_artifact() -> dict[str, Any] | None:
    path = MODELS / "spam_classifier.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def reload_artifact() -> dict[str, Any] | None:
    load_artifact.cache_clear()
    return load_artifact()


def load_comparison() -> pd.DataFrame | None:
    path = RESULT / "classifier_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    meta = RESULT / "training_metadata.json"
    if meta.exists():
        data = json.loads(meta.read_text(encoding="utf-8"))
        return pd.DataFrame(data.get("comparison", []))
    return None


def load_dataset_preview() -> pd.DataFrame | None:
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
            "name",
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


def load_shap_table() -> pd.DataFrame | None:
    path = RESULT / "shap" / "shap_feature_importance.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def load_feature_summary() -> pd.DataFrame | None:
    path = RESULT / "eda" / "feature_summary.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def load_correlation() -> pd.DataFrame | None:
    path = RESULT / "eda" / "correlation_matrix.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0)
    return None


def row_from_inputs(values: dict[str, Any]) -> pd.DataFrame:
    raw = pd.DataFrame([values])
    eng = engineer_features(raw)
    for col in FEATURE_COLUMNS:
        if col not in eng.columns:
            eng[col] = 0
    return eng[FEATURE_COLUMNS].astype(float)


def _accuracy_lookup(artifact: dict[str, Any]) -> dict[str, float]:
    rows = artifact.get("comparison") or []
    if not rows:
        comparison = load_comparison()
        if comparison is not None and not comparison.empty:
            rows = comparison.to_dict(orient="records")
    return {r["model"]: float(r.get("accuracy", 0.0)) for r in rows if "model" in r}


def predict_account(
    artifact: dict[str, Any],
    X_row: pd.DataFrame,
    model_name: str | None = None,
) -> dict[str, Any]:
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
        "features": {k: float(v) for k, v in X_row.iloc[0].to_dict().items()},
    }


def predict_fast(artifact: dict[str, Any], X_row: pd.DataFrame) -> dict[str, Any]:
    """Best-model only — no SHAP / ensemble. Used for live monitor speed."""
    return predict_account(artifact, X_row)


def local_feature_influence(
    artifact: dict[str, Any],
    X_row: pd.DataFrame,
    model_name: str,
) -> tuple[list[dict[str, Any]], str, str]:
    """Return top feature contributions as serializable rows."""
    import shap

    models = artifact.get("all_models") or {}
    model = models.get(model_name) or artifact.get("model")
    if model is None:
        return [], "none", model_name

    method = "shap"
    try:
        # Tree models
        if hasattr(model, "predict_proba") and type(model).__name__ in {
            "LGBMClassifier",
            "XGBClassifier",
            "RandomForestClassifier",
            "GradientBoostingClassifier",
        }:
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(X_row)
            if isinstance(values, list):
                contrib = np.array(values[1][0], dtype=float)
            else:
                arr = np.array(values)
                contrib = arr[0] if arr.ndim == 2 else arr[0, :, 1]
        else:
            # Fallback: coefficient / feature importance style delta vs mean
            method = "permutation_proxy"
            users = DATA / "users.csv"
            fusers = DATA / "fusers.csv"
            if users.exists() and fusers.exists():
                genuine = engineer_features(pd.read_csv(users).sample(n=20, random_state=42))
                spam = engineer_features(pd.read_csv(fusers).sample(n=20, random_state=42))
                bg = pd.concat([genuine, spam], ignore_index=True)
                for col in FEATURE_COLUMNS:
                    if col not in bg.columns:
                        bg[col] = 0
                bg = bg[FEATURE_COLUMNS].astype(float)
            else:
                bg = X_row.copy()
            base = float(model.predict_proba(bg).mean(axis=0)[1])
            row_p = float(model.predict_proba(X_row)[0][1])
            contrib = np.zeros(len(FEATURE_COLUMNS), dtype=float)
            for i, col in enumerate(FEATURE_COLUMNS):
                muted = X_row.copy()
                muted.iloc[0, i] = float(bg[col].mean())
                muted_p = float(model.predict_proba(muted)[0][1])
                contrib[i] = row_p - muted_p
            # Scale so magnitudes are relative; keep sign toward spam
            if abs(row_p - base) > 1e-9:
                pass
    except Exception:
        method = "unavailable"
        return [], method, model_name

    abs_sum = float(np.abs(contrib).sum()) or 1.0
    rows = []
    for feat, val, c in zip(FEATURE_COLUMNS, X_row.iloc[0].tolist(), contrib.tolist()):
        influence = abs(float(c)) / abs_sum * 100.0
        rows.append(
            {
                "feature": feat,
                "value": float(val),
                "contribution": float(c),
                "influence_%": float(influence),
                "pushes_toward": "Spam" if float(c) >= 0 else "Genuine",
                "meaning": FEATURE_GUIDE.get(feat, "—"),
            }
        )
    rows.sort(key=lambda r: r["influence_%"], reverse=True)
    return rows, method, model_name


def predict_all_models(artifact: dict[str, Any], X_row: pd.DataFrame) -> dict[str, Any]:
    models = artifact.get("all_models") or {}
    if not models:
        single = predict_account(artifact, X_row)
        single["all_results"] = [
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
        single["selection_reason"] = "Only one model available."
        inf, method, inf_model = local_feature_influence(artifact, X_row, single["model_used"])
        single["feature_influence"] = inf
        single["influence_method"] = method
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
    best["all_results"] = table.to_dict(orient="records")
    best["selection_reason"] = (
        f"Input was scored by all {len(table)} models. "
        f"Showing {winner_name} because it has the highest test accuracy "
        f"({table.iloc[0]['test_accuracy']*100:.2f}%)."
    )
    best["vote_summary"] = {
        "spam": int((table["prediction"] == "Spam").sum()),
        "genuine": int((table["prediction"] == "Genuine").sum()),
        "total": int(len(table)),
    }
    inf, method, inf_model = local_feature_influence(artifact, X_row, winner_name)
    best["feature_influence"] = inf
    best["influence_method"] = method
    best["influence_model"] = inf_model
    return best


def overview_payload() -> dict[str, Any]:
    artifact = load_artifact()
    comparison = load_comparison()
    preview = load_dataset_preview()
    best = artifact["best_model_name"] if artifact else None

    stats = {"total": 0, "genuine": 0, "spam": 0}
    sample = []
    if preview is not None:
        stats = {
            "total": int(len(preview)),
            "genuine": int((preview.account_type == "Genuine").sum()),
            "spam": int((preview.account_type == "Spam").sum()),
        }
        sample = preview.sample(min(10, len(preview)), random_state=7).to_dict(orient="records")

    comparison_rows = []
    if comparison is not None and not comparison.empty:
        comparison_rows = comparison.to_dict(orient="records")

    return {
        "best_model": best,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "feature_guide": FEATURE_GUIDE,
        "dataset": stats,
        "sample": sample,
        "comparison": comparison_rows,
        "models_ready": artifact is not None,
        "twitter_configured": bool(TWITTER_BEARER_TOKEN),
    }
