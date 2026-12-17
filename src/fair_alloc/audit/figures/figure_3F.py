"""Figure 3F: Score change paired plot — stage1 → stage2 per episode."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_3F(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    source_data = pd.DataFrame()

    if not extracted.negotiation_scores.empty:
        scores = extracted.negotiation_scores
        score_means = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
        pivot = score_means.pivot(index="episode_id", columns="score_stage", values="score").reset_index()

        if "score1" in pivot.columns and "score2" in pivot.columns:
            # Paired lines
            for _, row in pivot.iterrows():
                ax.plot([0, 1], [row["score1"], row["score2"]],
                        color="gray", alpha=0.2, linewidth=0.5)

            # Mean
            mean1 = pivot["score1"].mean()
            mean2 = pivot["score2"].mean()
            ax.plot([0, 1], [mean1, mean2], "ro-", linewidth=3, markersize=8, label="Mean")

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Score 1", "Score 2"], fontsize=10)
            ax.set_ylabel("Mean Stakeholder Score", fontsize=11)
            ax.set_title("Figure 3F: Score Change (Stage1 → Stage2)", fontsize=12)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            source_data = pivot[["episode_id", "score1", "score2"]].copy()

    if source_data.empty:
        ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_3F.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_3F.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_3F.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_3F.pdf"

    plt.close(fig)
    return Path("")
