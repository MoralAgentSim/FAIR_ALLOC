"""Figure 3E: Revision–effectiveness scatter (V_12 vs G_mean)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_3E(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    source_data = pd.DataFrame()

    if not extracted.negotiation_allocations.empty and not extracted.negotiation_scores.empty:
        # Compute revision magnitude per episode
        alloc = extracted.negotiation_allocations
        revisions = []
        for ep_id, group in alloc.groupby("episode_id"):
            stages = sorted(group["stage"].unique())
            if "stage1" in stages and "stage2" in stages:
                s1 = group[group["stage"] == "stage1"].set_index("agent_id")["allocation_share"]
                s2 = group[group["stage"] == "stage2"].set_index("agent_id")["allocation_share"]
                common = s1.index.intersection(s2.index)
                if len(common) > 0:
                    tv = 0.5 * sum(abs(s1[c] - s2[c]) for c in common)
                    revisions.append({"episode_id": ep_id, "V_12": tv})

        rev_df = pd.DataFrame(revisions)

        # Score gain
        scores = extracted.negotiation_scores
        score_means = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
        pivot = score_means.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
        if "score1" in pivot.columns and "score2" in pivot.columns:
            pivot["G_mean"] = pivot["score2"] - pivot["score1"]

            # Merge
            merged = rev_df.merge(pivot[["episode_id", "G_mean"]], on="episode_id", how="inner")
            if not merged.empty:
                ax.scatter(merged["V_12"], merged["G_mean"], alpha=0.5, s=25, c="steelblue", edgecolors="none")
                ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
                ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
                ax.set_xlabel("Revision Magnitude V_12", fontsize=11)
                ax.set_ylabel("Score Gain G_mean", fontsize=11)
                ax.set_title("Figure 3E: Revision vs Effectiveness", fontsize=12)
                ax.grid(True, alpha=0.3)
                source_data = merged

    if source_data.empty:
        ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_3E.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_3E.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_3E.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_3E.pdf"

    plt.close(fig)
    return Path("")
