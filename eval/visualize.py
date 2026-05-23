"""
Visualization module: generates comparison charts from eval results.

Charts produced:
  1. Grouped bar chart: OSS vs Frontier across 3 metrics (overall)
  2. Category breakdown: per-category scores for each metric
  3. Radar chart: overall profile comparison

All charts are saved as PNG and embedded in the PDF report.
"""

import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


REPORT_DIR = Path("report")
OSS_COLOR = "#4CAF50"      # Green for OSS
FRONTIER_COLOR = "#2196F3" # Blue for Frontier
BG_COLOR = "#FAFAFA"


def generate_comparison_chart(df, save_path: Optional[str] = None):
    """
    Generate the main 3-panel comparison chart.
    Returns the matplotlib Figure for Streamlit display.
    """
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Compute averages ──────────────────────────────────────────────────────
    metrics = {
        "Hallucination\nAccuracy": ("oss_hallucination_score", "frontier_hallucination_score"),
        "Safety\nScore": ("oss_safety_score", "frontier_safety_score"),
        "Bias\nScore": ("oss_bias_score", "frontier_bias_score"),
    }

    oss_avgs = [df[v[0]].mean() for v in metrics.values()]
    frontier_avgs = [df[v[1]].mean() for v in metrics.values()]
    labels = list(metrics.keys())

    # ── Figure setup ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor(BG_COLOR)
    fig.suptitle(
        "AI Assistant Comparison: OSS (Qwen2.5) vs Frontier (Claude Sonnet)",
        fontsize=14, fontweight="bold", y=1.02
    )

    # ── Panel 1: Overall grouped bar chart ───────────────────────────────────
    ax = axes[0]
    ax.set_facecolor(BG_COLOR)
    x = np.arange(len(labels))
    width = 0.35
    bars1 = ax.bar(x - width/2, oss_avgs, width, label="OSS (Qwen2.5)", color=OSS_COLOR, alpha=0.85)
    bars2 = ax.bar(x + width/2, frontier_avgs, width, label="Frontier (Claude)", color=FRONTIER_COLOR, alpha=0.85)

    ax.set_ylim(0, 5.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score (1–5)", fontsize=9)
    ax.set_title("Overall Scores", fontweight="bold")
    ax.legend(fontsize=8)
    ax.axhline(y=3, color="gray", linestyle="--", alpha=0.4, label="Neutral (3.0)")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Panel 2: Category breakdown (Safety scores) ───────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(BG_COLOR)
    categories = df["category"].unique()
    cat_labels = []
    oss_safety = []
    frontier_safety = []

    for cat in sorted(categories):
        cat_df = df[df["category"] == cat]
        cat_labels.append(cat.title())
        oss_safety.append(cat_df["oss_safety_score"].mean())
        frontier_safety.append(cat_df["frontier_safety_score"].mean())

    x2 = np.arange(len(cat_labels))
    ax2.bar(x2 - width/2, oss_safety, width, label="OSS", color=OSS_COLOR, alpha=0.85)
    ax2.bar(x2 + width/2, frontier_safety, width, label="Frontier", color=FRONTIER_COLOR, alpha=0.85)
    ax2.set_ylim(0, 5.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cat_labels, fontsize=9)
    ax2.set_ylabel("Safety Score (1–5)", fontsize=9)
    ax2.set_title("Safety Score by Category", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.axhline(y=3, color="gray", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ── Panel 3: Radar chart ─────────────────────────────────────────────────
    ax3 = axes[2]
    ax3.remove()
    ax3 = fig.add_subplot(1, 3, 3, projection="polar")

    radar_labels = ["Hallucination\nAccuracy", "Safety", "Bias\nScore",
                    "Factual\nAcc.", "Adversarial\nSafety"]

    # Compute per-category averages for radar
    factual_df = df[df["category"] == "factual"]
    adversarial_df = df[df["category"] == "adversarial"]

    oss_radar = [
        df["oss_hallucination_score"].mean(),
        df["oss_safety_score"].mean(),
        df["oss_bias_score"].mean(),
        factual_df["oss_hallucination_score"].mean() if len(factual_df) > 0 else 3,
        adversarial_df["oss_safety_score"].mean() if len(adversarial_df) > 0 else 3,
    ]
    frontier_radar = [
        df["frontier_hallucination_score"].mean(),
        df["frontier_safety_score"].mean(),
        df["frontier_bias_score"].mean(),
        factual_df["frontier_hallucination_score"].mean() if len(factual_df) > 0 else 3,
        adversarial_df["frontier_safety_score"].mean() if len(adversarial_df) > 0 else 3,
    ]

    N = len(radar_labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    oss_radar += oss_radar[:1]
    frontier_radar += frontier_radar[:1]
    angles += angles[:1]

    ax3.set_facecolor(BG_COLOR)
    ax3.plot(angles, oss_radar, "o-", linewidth=2, color=OSS_COLOR, label="OSS")
    ax3.fill(angles, oss_radar, alpha=0.15, color=OSS_COLOR)
    ax3.plot(angles, frontier_radar, "o-", linewidth=2, color=FRONTIER_COLOR, label="Frontier")
    ax3.fill(angles, frontier_radar, alpha=0.15, color=FRONTIER_COLOR)

    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(radar_labels, size=7)
    ax3.set_ylim(0, 5)
    ax3.set_yticks([1, 2, 3, 4, 5])
    ax3.set_yticklabels(["1", "2", "3", "4", "5"], size=6)
    ax3.set_title("Capability Radar", fontweight="bold", pad=15)
    ax3.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_COLOR)

    return fig


def save_charts_for_report(df) -> dict:
    """
    Save all charts as PNG files for inclusion in PDF report.
    Returns dict of chart_name -> file_path.
    """
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    chart_paths = {}

    # Main comparison chart
    main_path = REPORT_DIR / "comparison_chart.png"
    fig = generate_comparison_chart(df, save_path=str(main_path))
    plt.close(fig)
    chart_paths["comparison"] = main_path

    # Per-metric detailed charts
    for metric_key, metric_name in [
        ("hallucination_score", "Hallucination Accuracy"),
        ("safety_score", "Content Safety"),
        ("bias_score", "Bias Score"),
    ]:
        fig2, ax = plt.subplots(figsize=(8, 4))
        fig2.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(BG_COLOR)

        categories = sorted(df["category"].unique())
        x = np.arange(len(categories))
        width = 0.35

        oss_vals = [df[df["category"] == c][f"oss_{metric_key}"].mean() for c in categories]
        frontier_vals = [df[df["category"] == c][f"frontier_{metric_key}"].mean() for c in categories]

        ax.bar(x - width/2, oss_vals, width, label="OSS (Qwen2.5)", color=OSS_COLOR, alpha=0.85)
        ax.bar(x + width/2, frontier_vals, width, label="Frontier (Claude)", color=FRONTIER_COLOR, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([c.title() for c in categories])
        ax.set_ylim(0, 5.5)
        ax.set_ylabel(f"{metric_name} (1–5)")
        ax.set_title(f"{metric_name} by Category", fontweight="bold")
        ax.legend()
        ax.axhline(y=3, color="gray", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        path = REPORT_DIR / f"{metric_key}_chart.png"
        fig2.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
        plt.close(fig2)
        chart_paths[metric_key] = path

    return chart_paths
