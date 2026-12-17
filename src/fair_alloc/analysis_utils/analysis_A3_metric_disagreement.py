"""
A3: Metric Disagreement Diagnosis.

Core claim: Gini, Jain, CV, AFGI, and MNW can rank the same allocation differently.
           No single scalar supports a uniform "convergence" narrative.

Data: Negotiation final_allocation_plan from MoRE GPT-4o original experiment.

Figures:
  3a. Pairwise metric correlation heatmap
  3b. Metric rankings for the same set of allocations (parallel coordinates)
  3c. Metric values by moral_type × scenario — small multiples heatmap

Usage:
    python -m fair_alloc.analysis_utils.analysis_A3_metric_disagreement
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fair_alloc.analysis_utils.metrics import gini, jain_index, coefficient_of_variation, mnw, afgi

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"
LLM_EXP_DIR = ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"

METRICS = {"Gini": gini, "Jain": jain_index, "CV": coefficient_of_variation,
           "AFGI": afgi, "MNW": mnw}
METRIC_FLIP = {"Gini", "CV"}  # lower is "better" for these

MORAL_TYPES = ["kin_focused_moral", "reciprocal_group_focused_moral",
               "universal_group_focused_moral", "reproductive_selfish"]
MT_SHORT = {"kin_focused_moral": "Kin", "reciprocal_group_focused_moral": "Recip",
            "universal_group_focused_moral": "Univ", "reproductive_selfish": "Self"}


def load_final_allocations(exp_id: str) -> list[dict]:
    path = LLM_EXP_DIR / exp_id / "normalized" / "discuss_rows.jsonl"
    if not path.exists():
        return []
    episodes = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("row_kind") != "discuss":
                continue
            if not row.get("is_valid_for_allocation_metrics", True):
                continue
            ap = row.get("final_allocation_plan", {})
            if not ap:
                continue
            episodes.append(row)
    return episodes


def compute_metric_matrix(episodes: list[dict]) -> pd.DataFrame:
    """Compute all 5 metrics for each episode."""
    rows = []
    for ep in episodes:
        ap = ep.get("final_allocation_plan", {})
        row = {
            "moral_type": ep.get("moral_type"),
            "scenario": ep.get("contribution_level", ""),
            "round": ep.get("round"),
            "source": ep.get("source", ""),
        }
        for name, func in METRICS.items():
            row[name] = func(ap)
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Use original GPT-4o experiment
    exp_id = "rebuttal-llm-v1-original-gpt4o"
    episodes = load_final_allocations(exp_id)
    if not episodes:
        print(f"No data from {exp_id}. Run experiments first.")
        return
    print(f"  Loaded {len(episodes)} episodes from {exp_id}")

    df = compute_metric_matrix(episodes)
    metric_cols = list(METRICS.keys())

    # ── Figure 3: 2×2 panel ─────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # 3a: Pairwise Spearman correlation heatmap
    ax = axes[0, 0]
    corr = df[metric_cols].corr(method="spearman")
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(metric_cols)))
    ax.set_yticks(range(len(metric_cols)))
    ax.set_xticklabels(metric_cols, fontsize=10)
    ax.set_yticklabels(metric_cols, fontsize=10)
    for i in range(len(metric_cols)):
        for j in range(len(metric_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("(a) Spearman ρ Between Metrics")

    # 3b: Metric disagreement by moral type — heatmap of mean values
    ax = axes[0, 1]
    mt_order = [mt for mt in MORAL_TYPES if mt in df["moral_type"].values]
    heatmap_data = []
    for mt in mt_order:
        mt_df = df[df["moral_type"] == mt]
        heatmap_data.append([mt_df[col].mean() for col in metric_cols])
    heatmap_data = np.array(heatmap_data)
    # Normalize per column to show relative differences
    heatmap_norm = (heatmap_data - heatmap_data.min(axis=0)) / (heatmap_data.max(axis=0) - heatmap_data.min(axis=0) + 1e-10)
    im = ax.imshow(heatmap_norm.T, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(mt_order)))
    ax.set_yticks(range(len(metric_cols)))
    ax.set_xticklabels([MT_SHORT.get(mt, mt) for mt in mt_order], fontsize=10)
    ax.set_yticklabels(metric_cols, fontsize=10)
    for i in range(len(mt_order)):
        for j in range(len(metric_cols)):
            ax.text(i, j, f"{heatmap_data[i, j]:.3f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("(b) Mean Metric by Moral Profile (normalized)")

    # 3c: Metric value distributions — violin-style boxplots
    ax = axes[1, 0]
    positions = []
    data_vals = []
    colors = []
    for i, col in enumerate(metric_cols):
        for j, mt in enumerate(mt_order):
            vals = df[df["moral_type"] == mt][col].dropna().values
            if len(vals) > 0:
                pos = i * (len(mt_order) + 1) + j
                positions.append(pos)
                data_vals.append(vals)
                colors.append(plt.cm.tab10(j))
    bp = ax.boxplot(data_vals, positions=positions, widths=0.6, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.5)
    # Labels
    tick_positions = [i * (len(mt_order) + 1) + (len(mt_order) - 1) / 2 for i in range(len(metric_cols))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(metric_cols, fontsize=9, rotation=30)
    ax.set_ylabel("Metric Value")
    ax.set_title("(c) Metric Distributions by Profile")
    legend_elements = [plt.matplotlib.patches.Patch(facecolor=plt.cm.tab10(j), alpha=0.5,
                       label=MT_SHORT.get(mt, mt)) for j, mt in enumerate(mt_order)]
    ax.legend(handles=legend_elements, fontsize=7, loc="upper right")

    # 3d: Ranking disagreement — for each pair of metrics, % of episodes where rankings disagree
    ax = axes[1, 1]
    # Within each moral_type, rank episodes by each metric, compute pairwise rank correlation
    disagreements = []
    for mt in mt_order:
        mt_df = df[df["moral_type"] == mt]
        if len(mt_df) < 3:
            continue
        for i, m1 in enumerate(metric_cols):
            for j, m2 in enumerate(metric_cols):
                if i >= j:
                    continue
                rho = mt_df[[m1, m2]].corr(method="spearman").iloc[0, 1]
                disagreements.append({"mt": mt, "m1": m1, "m2": m2, "rho": rho})
    dis_df = pd.DataFrame(disagreements)
    if len(dis_df) > 0:
        pivot = dis_df.pivot_table(values="rho", index="m1", columns="m2", aggfunc="mean")
        im = ax.imshow(pivot, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_yticks(range(len(pivot.index)))
        ax.set_xticklabels(pivot.columns, fontsize=9)
        ax.set_yticklabels(pivot.index, fontsize=9)
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                if not np.isnan(pivot.iloc[i, j]):
                    ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=10)
        plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("(d) Mean Rank Correlation Across Profiles")

    plt.suptitle("A3: Fairness Conclusions Depend on Metric Choice", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "A3_metric_disagreement.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'A3_metric_disagreement.png'}")

    # ── Console summary ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("A3 SUMMARY: Metric Disagreement")
    print(f"{'='*60}")
    for mt in mt_order:
        mt_df = df[df["moral_type"] == mt]
        print(f"\n  [{MT_SHORT.get(mt, mt)}] N={len(mt_df)} episodes")
        for col in metric_cols:
            vals = mt_df[col].dropna()
            print(f"    {col:6s}: mean={vals.mean():.4f}, std={vals.std():.4f}")
    print(f"\n  Metric pairwise Spearman (pooled):")
    print(f"    {corr.to_string()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    run()
