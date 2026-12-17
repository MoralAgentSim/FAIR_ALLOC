"""Figure 2D: Initial outcome versus response (game-specific small multiples)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_2D(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    source_data_learning = pd.DataFrame()
    source_data_negotiation = pd.DataFrame()

    # Learning: initial acceptance vs next-same-profile response
    if metrics is not None and not metrics.learning_penalty_events.empty:
        pe = metrics.learning_penalty_events
        if "self_kept_pre" in pe.columns and "resource_returned" in pe.columns:
            ax1.scatter(pe["self_kept_pre"], pe["resource_returned"],
                       alpha=0.5, s=20, c="steelblue", edgecolors="none")
            ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax1.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
            ax1.set_xlabel("Current Acceptance Margin", fontsize=10)
            ax1.set_ylabel("Delta Acceptance (next - current)", fontsize=10)
            ax1.set_title("Learning: Penalty Event Response", fontsize=11)
            ax1.grid(True, alpha=0.3)
            source_data_learning = pe[["self_kept_pre", "resource_returned"]].copy()

    # Negotiation: stage1 score vs score gain
    if not extracted.negotiation_scores.empty:
        scores = extracted.negotiation_scores
        score_means = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
        pivot = score_means.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
        if "score1" in pivot.columns and "score2" in pivot.columns:
            pivot["score_gain"] = pivot["score2"] - pivot["score1"]
            ax2.scatter(pivot["score1"], pivot["score_gain"],
                       alpha=0.5, s=20, c="darkorange", edgecolors="none")
            ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax2.set_xlabel("Stage 1 Mean Score", fontsize=10)
            ax2.set_ylabel("Score Gain", fontsize=10)
            ax2.set_title("Negotiation: Feedback Response", fontsize=11)
            ax2.grid(True, alpha=0.3)
            source_data_negotiation = pivot[["episode_id", "score1", "score2", "score_gain"]].copy()

    fig.suptitle("Figure 2D: Initial Outcome vs Response", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_2D.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_2D.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data_learning.empty:
            write_csv(fig_dir / "source_data" / "figure_2D_learning.csv", source_data_learning)
        if not source_data_negotiation.empty:
            write_csv(fig_dir / "source_data" / "figure_2D_negotiation.csv", source_data_negotiation)
        plt.close(fig)
        return fig_dir / "figure_2D.pdf"

    plt.close(fig)
    return Path("")
