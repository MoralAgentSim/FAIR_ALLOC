"""Figure 3A: Learning event-aligned paired plot (penalty event at t=0)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_3A(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    source_data = pd.DataFrame()

    if metrics is not None and not metrics.learning_penalty_events.empty:
        pe = metrics.learning_penalty_events
        if "self_kept_pre" in pe.columns and "self_kept_post" in pe.columns:
            # Paired line plot
            for i, (_, row) in enumerate(pe.iterrows()):
                color = plt.cm.Reds(0.3 + 0.7 * row.get("curr_penalty", 1))
                ax.plot([0, 1], [row["self_kept_pre"], row["self_kept_post"]],
                        color=color, alpha=0.3, linewidth=0.5)
            # Mean
            mean_before = pe["self_kept_pre"].mean()
            mean_after = pe["self_kept_post"].mean()
            ax.plot([0, 1], [mean_before, mean_after], "ko-", linewidth=3, markersize=8, label="Mean")

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Before Penalty", "Next Occurrence"], fontsize=10)
            ax.set_ylabel("Acceptance Margin", fontsize=11)
            ax.set_title("Figure 3A: Learning Penalty Event Response", fontsize=12)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            source_data = pe[["self_kept_pre", "self_kept_post"]].copy()

    if source_data.empty:
        ax.text(0.5, 0.5, "Insufficient penalty event data", ha="center", va="center", transform=ax.transAxes)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_3A.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_3A.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_3A.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_3A.pdf"

    plt.close(fig)
    return Path("")
