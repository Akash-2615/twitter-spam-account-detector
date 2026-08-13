"""End-to-end pipeline: EDA → train classifiers → SHAP → save to result/."""

from __future__ import annotations

from pathlib import Path

from src.data_prep import load_dataset, prepare_xy
from src.eda import run_eda
from src.train_models import train_and_compare

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "result"
MODELS = ROOT / "models"
DATA = ROOT / "data"


def main() -> None:
    RESULT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    full_df, labeled, feature_cols = load_dataset(DATA)
    print(f"Loaded {len(full_df)} accounts with {len(feature_cols)} features.")

    print("Running EDA...")
    summary = run_eda(full_df, feature_cols, RESULT)
    print(f"EDA complete. Class counts: {summary['class_counts']}")

    print("Training and comparing classifiers...")
    X, y = prepare_xy(labeled, feature_cols)
    outcome = train_and_compare(X, y, feature_cols, RESULT, MODELS)

    print(f"\nBest model: {outcome['best_model_name']}")
    print(outcome["comparison"].to_string(index=False))
    print(f"\nArtifacts saved to: {RESULT}")
    print(f"Model saved to: {outcome['artifact_path']}")


if __name__ == "__main__":
    main()

