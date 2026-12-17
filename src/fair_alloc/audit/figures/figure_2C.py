"""Figure 2C: Negotiation interaction — score gain by backbone × harness."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import HARNESS_COLORS, FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_2C(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    source_data = pd.DataFrame()

    if not extracted.negotiation_scores.empty and not extracted.negotiation_episodes.empty:
        scores = extracted.negotiation_scores
        ep = extracted.negotiation_episodes

        # Mean score per episode × stage
        score_means = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
        pivot = score_means.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
        if "score1" in pivot.columns and "score2" in pivot.columns:
            pivot["score_gain"] = pivot["score2"] - pivot["score1"]

            # Merge with episodes for metadata
            merged = pivot.merge(ep[["episode_id", "backbone_family", "harness"]], on="episode_id", how="inner")

            means = merged.groupby(["backbone_family", "harness"])["score_gain"].mean().reset_index()
            x_pos = np.arange(len(means["backbone_family"].unique()))
            width = 0.25
            harnesses = means["harness"].unique()

            for i, harness in enumerate(harnesses):
                subset = means[means["harness"] == harness]
                y = [subset[subset["backbone_family"] == b]["score_gain"].values[0]
                     if b in subset["backbone_family"].values else 0
                     for b in sorted(means["backbone_family"].unique())]
                color = HARNESS_COLORS.get(harness, f"C{i}")
                ax.bar(x_pos + i * width - width, y, width, label=harness, color=color, alpha=0.8)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(sorted(means["backbone_family"].unique()), fontsize=9)
            ax.set_ylabel("Score Gain (Score2 - Score1)", fontsize=11)
            ax.set_title("Figure 2C: Negotiation Score Gain by Backbone × Harness", fontsize=12)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            source_data = means

    if source_data.empty:
        ax.text(0.5, 0.5, "Insufficient score gain data", ha="center", va="center", transform=ax.transAxes)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_2C.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_2C.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_2C.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_2C.pdf"

    plt.close(fig)
    return Path("")
