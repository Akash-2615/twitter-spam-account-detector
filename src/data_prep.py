"""Load and engineer features for Twitter spam / fake-profile classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "statuses_count",
    "followers_count",
    "friends_count",
    "favourites_count",
    "listed_count",
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "profile_use_background_image",
    "profile_background_tile",
    "protected",
    "verified",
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

BOOL_COLS = [
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "profile_use_background_image",
    "profile_background_tile",
    "protected",
    "verified",
]


def _to_bool_int(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    mapped = series.map({True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0})
    return mapped.fillna(0).astype(int)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in BOOL_COLS:
        if col in out.columns:
            out[col] = _to_bool_int(out[col])
        else:
            out[col] = 0

    for col in [
        "statuses_count",
        "followers_count",
        "friends_count",
        "favourites_count",
        "listed_count",
    ]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).clip(lower=0)

    out["has_url"] = out["url"].notna().astype(int) if "url" in out.columns else 0
    out["has_description"] = (
        out["description"].fillna("").astype(str).str.strip().ne("").astype(int)
        if "description" in out.columns
        else 0
    )
    out["has_location"] = (
        out["location"].fillna("").astype(str).str.strip().ne("").astype(int)
        if "location" in out.columns
        else 0
    )
    out["name_length"] = (
        out["name"].fillna("").astype(str).str.len() if "name" in out.columns else 0
    )
    out["screen_name_length"] = (
        out["screen_name"].fillna("").astype(str).str.len()
        if "screen_name" in out.columns
        else 0
    )
    out["description_length"] = (
        out["description"].fillna("").astype(str).str.len()
        if "description" in out.columns
        else 0
    )

    followers = out["followers_count"].astype(float)
    friends = out["friends_count"].astype(float)
    statuses = out["statuses_count"].astype(float)
    favourites = out["favourites_count"].astype(float)
    listed = out["listed_count"].astype(float)

    out["followers_friends_ratio"] = followers / (friends + 1.0)
    out["friends_followers_ratio"] = friends / (followers + 1.0)
    out["favourites_statuses_ratio"] = favourites / (statuses + 1.0)
    out["listed_followers_ratio"] = listed / (followers + 1.0)

    return out


def load_dataset(
    data_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (full dataframe with label, feature matrix X + y frame, feature names)."""
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parents[1] / "data"
    genuine = pd.read_csv(root / "users.csv")
    spam = pd.read_csv(root / "fusers.csv")

    genuine = engineer_features(genuine)
    spam = engineer_features(spam)

    genuine["label"] = 0  # Genuine
    spam["label"] = 1  # Spam / Fake

    common = [c for c in FEATURE_COLUMNS if c in genuine.columns and c in spam.columns]
    frame = pd.concat(
        [genuine[common + ["label"]], spam[common + ["label"]]],
        ignore_index=True,
    )
    frame = frame.replace([np.inf, -np.inf], np.nan).fillna(0)
    frame["account_type"] = frame["label"].map({0: "Genuine", 1: "Spam"})
    return frame, frame[common + ["label"]], common


def prepare_xy(frame: pd.DataFrame, feature_cols: list[str]):
    X = frame[feature_cols].astype(float)
    y = frame["label"].astype(int)
    return X, y
