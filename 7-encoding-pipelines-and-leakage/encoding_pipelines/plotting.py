from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PALETTE = {
    "primary": "#5b8dd9",
    "positive": "#e05c5c",
    "neutral": "#888888",
    "highlight": "#f5a623",
    "green": "#5cb85c",
}


def plot_category_frequency(
    series: pd.Series, top_n: int = 60, title: str | None = None
) -> plt.Figure:
    """Sorted category counts, to show the long tail a rare-label step will absorb."""
    counts = series.value_counts().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(min(top_n, len(counts))), counts.values[:top_n], color=PALETTE["primary"])
    ax.set_xlabel(f"Category rank (top {min(top_n, len(counts))} of {len(counts)})")
    ax.set_ylabel("Row count")
    ax.set_title(title or f"{series.name}: category frequency, sorted", fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cv_score_comparison(
    labels: list[str],
    scores: list[np.ndarray],
    metric_name: str = "ROC AUC",
    title: str | None = None,
    highlight_index: int | None = None,
) -> plt.Figure:
    """Bar plot of mean CV score per scenario, with per-fold points overlaid."""
    means = [np.mean(s) for s in scores]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [PALETTE["primary"]] * len(labels)
    if highlight_index is not None:
        colors[highlight_index] = PALETTE["positive"]
    ax.bar(labels, means, color=colors, edgecolor="white")
    for i, s in enumerate(scores):
        ax.scatter([i] * len(s), s, color=PALETTE["neutral"], zorder=5, s=25)
    for i, m in enumerate(means):
        ax.text(i, m, f"{m:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel(metric_name)
    ax.set_title(title or f"{metric_name} by scenario (dots = individual folds)", fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig
