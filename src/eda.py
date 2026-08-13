"""Exploratory data analysis — figures and tables saved under result/."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def run_eda(df: pd.DataFrame, feature_cols: list[str], result_dir: Path) -> dict:
    result_dir.mkdir(parents=True, exist_ok=True)
    eda_dir = result_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "n_rows": int(len(df)),
        "n_features": int(len(feature_cols)),
        "class_counts": df["account_type"].value_counts().to_dict(),
        "missing_values": df[feature_cols].isna().sum().to_dict(),
    }

    desc = df[feature_cols].describe().T
    desc.to_csv(eda_dir / "feature_summary.csv")
    df[feature_cols + ["label", "account_type"]].to_csv(
        eda_dir / "processed_dataset_sample.csv", index=False
    )

    # Class balance
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["account_type"].value_counts()
    colors = ["#2a9d8f", "#e76f51"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white")
    ax.set_title("Account Type Distribution (Genuine vs Spam)")
    ax.set_ylabel("Number of Accounts")
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    fig.tight_layout()
    fig.savefig(eda_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Correlation heatmap
    corr = df[feature_cols + ["label"]].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr,
        cmap="RdBu_r",
        center=0,
        annot=False,
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(eda_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    corr.to_csv(eda_dir / "correlation_matrix.csv")

    # Key feature distributions by class
    key_feats = [
        "followers_count",
        "friends_count",
        "statuses_count",
        "favourites_count",
        "followers_friends_ratio",
        "friends_followers_ratio",
        "description_length",
        "listed_count",
    ]
    key_feats = [f for f in key_feats if f in feature_cols]
    n = len(key_feats)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    axes = axes.flatten()
    for i, feat in enumerate(key_feats):
        sns.boxplot(
            data=df,
            x="account_type",
            y=feat,
            hue="account_type",
            palette={"Genuine": "#2a9d8f", "Spam": "#e76f51"},
            legend=False,
            ax=axes[i],
            showfliers=False,
        )
        axes[i].set_title(feat)
        axes[i].set_xlabel("")
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Feature Distributions by Account Type", y=1.01, fontsize=14)
    fig.tight_layout()
    fig.savefig(eda_dir / "feature_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Binary profile flags
    binary = [
        c
        for c in [
            "default_profile",
            "default_profile_image",
            "geo_enabled",
            "verified",
            "has_url",
            "has_description",
            "has_location",
            "protected",
        ]
        if c in feature_cols
    ]
    rate = (
        df.groupby("account_type")[binary]
        .mean()
        .T.reset_index()
        .melt(id_vars="index", var_name="account_type", value_name="rate")
    )
    rate.rename(columns={"index": "feature"}, inplace=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=rate,
        x="feature",
        y="rate",
        hue="account_type",
        palette={"Genuine": "#2a9d8f", "Spam": "#e76f51"},
        ax=ax,
    )
    ax.set_title("Binary Feature Rates by Account Type")
    ax.set_ylabel("Proportion (1 = True)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(eda_dir / "binary_feature_rates.png", dpi=150)
    plt.close(fig)

    # Pair-like scatter for engagement
    fig, ax = plt.subplots(figsize=(8, 6))
    sample = df.sample(n=min(2000, len(df)), random_state=42)
    for label, color in [("Genuine", "#2a9d8f"), ("Spam", "#e76f51")]:
        part = sample[sample["account_type"] == label]
        ax.scatter(
            part["friends_count"] + 1,
            part["followers_count"] + 1,
            s=12,
            alpha=0.35,
            label=label,
            c=color,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Friends Count (log)")
    ax.set_ylabel("Followers Count (log)")
    ax.set_title("Followers vs Friends (log scale)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(eda_dir / "followers_vs_friends.png", dpi=150)
    plt.close(fig)

    with open(eda_dir / "eda_summary.txt", "w", encoding="utf-8") as f:
        f.write("Twitter Spam / Fake Profile — EDA Summary\n")
        f.write("=" * 50 + "\n")
        f.write(f"Total accounts: {summary['n_rows']}\n")
        f.write(f"Features used: {summary['n_features']}\n")
        f.write(f"Class counts: {summary['class_counts']}\n")
        f.write("\nFeature list:\n")
        for col in feature_cols:
            f.write(f"  - {col}\n")
        f.write("\nNotes:\n")
        f.write("  - Label 0 = Genuine (users.csv)\n")
        f.write("  - Label 1 = Spam / Fake (fusers.csv)\n")
        f.write("  - Dataset: LeadingIndiaAI Detecting Fake Profiles on Social Media\n")

    return summary
