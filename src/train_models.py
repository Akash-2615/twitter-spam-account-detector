"""Train multiple classifiers, evaluate, SHAP importance, persist artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CONFIDENCE_THRESHOLD = 0.70


class IsolationForestSpamClassifier(BaseEstimator, ClassifierMixin):
    """Semi-supervised spam detector: fit on Genuine accounts; outliers → Spam."""

    def __init__(self, n_estimators=300, random_state=42, contamination="auto"):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.contamination = contamination
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).astype(int)
        genuine = X[y == 0]
        if len(genuine) < 20:
            genuine = X
        spam_rate = float((y == 1).mean()) if len(y) else 0.2
        contamination = self.contamination
        if contamination == "auto":
            contamination = float(np.clip(spam_rate, 0.05, 0.49))
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model_.fit(genuine)
        # Calibrate score → probability on training data
        scores = -self.model_.decision_function(X)
        self._score_lo_ = float(np.percentile(scores, 5))
        self._score_hi_ = float(np.percentile(scores, 95))
        if self._score_hi_ <= self._score_lo_:
            self._score_hi_ = self._score_lo_ + 1e-6
        return self

    def _spam_proba(self, X) -> np.ndarray:
        scores = -self.model_.decision_function(np.asarray(X))
        scaled = (scores - self._score_lo_) / (self._score_hi_ - self._score_lo_)
        return np.clip(scaled, 0.0, 1.0)

    def predict_proba(self, X):
        spam = self._spam_proba(X)
        return np.column_stack([1.0 - spam, spam])

    def predict(self, X):
        return (self._spam_proba(X) >= 0.5).astype(int)


def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.08,
            num_leaves=31,
            random_state=42,
            class_weight="balanced",
            verbosity=-1,
            n_jobs=-1,
        ),
        "Isolation Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", IsolationForestSpamClassifier(n_estimators=300, random_state=42)),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
    }


def _predict_proba_positive(model, X) -> np.ndarray:
    proba = model.predict_proba(X)
    return proba[:, 1]


def evaluate_model(model, X_test, y_test) -> dict:
    y_prob = _predict_proba_positive(model, X_test)
    y_pred = (y_prob >= 0.5).astype(int)
    y_pred_thresh = np.where(
        (y_prob >= CONFIDENCE_THRESHOLD) | (y_prob <= 1 - CONFIDENCE_THRESHOLD),
        (y_prob >= 0.5).astype(int),
        -1,
    )
    confident_mask = y_pred_thresh != -1
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confident_coverage": float(confident_mask.mean()),
        "confident_accuracy": float(
            accuracy_score(y_test[confident_mask], y_pred_thresh[confident_mask])
            if confident_mask.any()
            else 0.0
        ),
    }
    return metrics, y_pred, y_prob


def train_and_compare(
    X: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
    result_dir: Path,
    models_dir: Path,
    progress_callback=None,
) -> dict:
    """Train and compare classifiers.

    progress_callback(event, payload) is optional. Events:
      - "start"  → {total, n_train, n_test}
      - "model"  → {index, total, name, metrics} after each model is scored
      - "phase"  → {phase} for later stages (plots / shap / save)
      - "done"   → {best_model_name, best_by_accuracy, comparison}
    """
    result_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    cmp_dir = result_dir / "model_comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    shap_dir = result_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = build_models()
    rows = []
    fitted = {}
    reports = {}
    total = len(models)

    if progress_callback:
        progress_callback(
            "start",
            {"total": total, "n_train": int(len(X_train)), "n_test": int(len(X_test))},
        )

    for idx, (name, model) in enumerate(models.items(), start=1):
        if progress_callback:
            progress_callback("phase", {"phase": f"Training {name} ({idx}/{total})…"})
        model.fit(X_train, y_train)
        metrics, y_pred, y_prob = evaluate_model(model, X_test, y_test)
        metrics["model"] = name
        rows.append(metrics)
        fitted[name] = model
        reports[name] = classification_report(
            y_test, y_pred, target_names=["Genuine", "Spam"], digits=4
        )
        if progress_callback:
            progress_callback(
                "model",
                {"index": idx, "total": total, "name": name, "metrics": metrics},
            )

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Genuine", "Spam"],
            yticklabels=["Genuine", "Spam"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — {name}")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        fig.tight_layout()
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        fig.savefig(cmp_dir / f"cm_{safe}.png", dpi=150)
        plt.close(fig)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}", color="#264653")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC — {name}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(cmp_dir / f"roc_{safe}.png", dpi=150)
        plt.close(fig)

    comparison = pd.DataFrame(rows).sort_values("f1", ascending=False)
    comparison.to_csv(cmp_dir / "classifier_comparison.csv", index=False)
    best_by_accuracy = str(
        comparison.sort_values("accuracy", ascending=False).iloc[0]["model"]
    )

    with open(cmp_dir / "classification_reports.txt", "w", encoding="utf-8") as f:
        for name, report in reports.items():
            f.write(f"\n{'=' * 60}\n{name}\n{'=' * 60}\n{report}\n")

    if progress_callback:
        progress_callback("phase", {"phase": "Building comparison plots…"})

    # Comparison bar chart
    melt = comparison.melt(
        id_vars="model",
        value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melt, x="model", y="score", hue="metric", ax=ax)
    ymin = max(0.0, float(melt["score"].min()) - 0.05)
    ax.set_ylim(ymin, 1.02)
    ax.set_title("Classifier Comparison")
    ax.tick_params(axis="x", rotation=25)
    ax.axhline(CONFIDENCE_THRESHOLD, color="#e76f51", linestyle="--", label="70% threshold")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(cmp_dir / "classifier_comparison.png", dpi=150)
    plt.close(fig)

    # Also save a focused F1 ranking plot for the UI
    fig, ax = plt.subplots(figsize=(10, 5))
    rank = comparison.sort_values("f1")
    colors = ["#e76f51" if m == "Isolation Forest" else "#264653" for m in rank["model"]]
    ax.barh(rank["model"], rank["f1"], color=colors)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score")
    ax.set_title("Model Ranking by F1 Score")
    for i, v in enumerate(rank["f1"].values):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(cmp_dir / "model_f1_ranking.png", dpi=150)
    plt.close(fig)

    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]

    if progress_callback:
        progress_callback("phase", {"phase": "Building ROC curves & feature importance…"})

    # Combined ROC
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in fitted.items():
        y_prob = _predict_proba_positive(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Classifiers")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(cmp_dir / "roc_all_models.png", dpi=150)
    plt.close(fig)

    # Feature importance (tree models)
    importance_frames = []
    for name in ["Random Forest", "XGBoost", "LightGBM", "Gradient Boosting"]:
        model = fitted[name]
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        else:
            continue
        importance_frames.append(
            pd.DataFrame({"feature": feature_cols, "importance": imp, "model": name})
        )
    if importance_frames:
        imp_df = pd.concat(importance_frames, ignore_index=True)
        imp_df.to_csv(result_dir / "feature_importance.csv", index=False)
        fig, ax = plt.subplots(figsize=(10, 8))
        top = (
            imp_df.groupby("feature")["importance"]
            .mean()
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )
        sns.barplot(data=top, y="feature", x="importance", color="#264653", ax=ax)
        ax.set_title("Mean Feature Importance (Tree Models)")
        fig.tight_layout()
        fig.savefig(result_dir / "feature_importance.png", dpi=150)
        plt.close(fig)

    # SHAP on best tree-ish model preferred
    if progress_callback:
        progress_callback("phase", {"phase": "Computing SHAP explanations…"})
    shap_model_name = best_name
    for preferred in ["LightGBM", "XGBoost", "Random Forest", "Gradient Boosting"]:
        if preferred in fitted:
            shap_model_name = preferred
            break
    shap_model = fitted[shap_model_name]
    X_shap = X_test.sample(n=min(400, len(X_test)), random_state=42)

    try:
        if shap_model_name in ["LightGBM", "XGBoost", "Random Forest", "Gradient Boosting"]:
            explainer = shap.TreeExplainer(shap_model)
            shap_values = explainer.shap_values(X_shap)
            # LightGBM may return list [neg, pos] or a single array depending on version
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            elif getattr(shap_values, "ndim", 1) == 3:
                shap_values = shap_values[:, :, 1]
        else:
            explainer = shap.Explainer(shap_model.predict_proba, X_train.sample(200, random_state=42))
            sv = explainer(X_shap)
            shap_values = sv.values[:, :, 1] if getattr(sv.values, "ndim", 1) == 3 else sv.values

        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_values, X_shap, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(shap_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_values, X_shap, plot_type="bar", show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(shap_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
        plt.close()

        mean_abs = np.abs(shap_values).mean(axis=0)
        shap_imp = pd.DataFrame(
            {"feature": feature_cols, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=False)
        shap_imp.to_csv(shap_dir / "shap_feature_importance.csv", index=False)
    except Exception as exc:  # noqa: BLE001
        with open(shap_dir / "shap_error.txt", "w", encoding="utf-8") as f:
            f.write(str(exc))

    # Persist best model + metadata
    if progress_callback:
        progress_callback("phase", {"phase": "Saving model artifacts…"})
    artifact = {
        "model": best_model,
        "feature_columns": feature_cols,
        "best_model_name": best_name,
        "best_by_accuracy": best_by_accuracy,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "label_map": {0: "Genuine", 1: "Spam"},
        "comparison": comparison.to_dict(orient="records"),
        "all_models": fitted,
    }
    joblib.dump(artifact, models_dir / "spam_classifier.joblib")
    joblib.dump(fitted, models_dir / "all_classifiers.joblib")

    meta = {
        "best_model": best_name,
        "best_by_accuracy": best_by_accuracy,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "feature_columns": feature_cols,
        "test_size": 0.2,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "comparison": comparison.to_dict(orient="records"),
    }
    with open(result_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    comparison.to_csv(result_dir / "classifier_comparison.csv", index=False)

    if progress_callback:
        progress_callback(
            "done",
            {
                "best_model_name": best_name,
                "best_by_accuracy": best_by_accuracy,
                "comparison": comparison,
            },
        )

    return {
        "best_model_name": best_name,
        "best_by_accuracy": best_by_accuracy,
        "comparison": comparison,
        "artifact_path": str(models_dir / "spam_classifier.joblib"),
        "X_test": X_test,
        "y_test": y_test,
    }
