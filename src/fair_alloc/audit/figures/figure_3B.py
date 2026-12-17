"""Figure 3B: Learning response forest — delta outcomes + recurrence."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_3B(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    source_data = pd.DataFrame()

    outcomes = ["resource_returned", "self_kept_change", "lowest_score_change"]
    titles = ["Delta Acceptance", "Delta Reserve", "Delta Min Score"]

    if metrics is not None and not metrics.learning_penalty_events.empty:
        pe = metrics.learning_penalty_events
        source_data = pe.copy()

        # Panels 1-3: boxplots of deltas
        for ax, outcome, title in zip(axes[:3], outcomes, titles):
            if outcome in pe.columns and pe[outcome].notna().any():
                ax.boxplot(pe[outcome].dropna(), vert=True, patch_artist=True)
                ax.set_title(title, fontsize=10)
                ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
                ax.set_ylabel("Change", fontsize=9)
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes, fontsize=10)

        # Panel 4: recurrence rate
        if "recurrence" in pe.columns:
            rate = pe["recurrence"].mean()
            axes[3].bar(["Recurrence"], [rate], color="coral", alpha=0.7)
            axes[3].set_ylim(0, 1)
            axes[3].set_title("Penalty Recurrence", fontsize=10)
            axes[3].set_ylabel("Rate", fontsize=9)
            axes[3].grid(True, alpha=0.3)
            # Also show recovery rate
            if "recovery" in pe.columns:
                recovery_rate = pe["recovery"].mean()
                axes[3].bar(["Recovery"], [recovery_rate], color="steelblue", alpha=0.7)
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No penalty event data", ha="center", va="center", transform=ax.transAxes, fontsize=10)

    fig.suptitle("Figure 3B: Learning Response Forest", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_3B.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_3B.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_3B.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_3B.pdf"
    plt.close(fig)
    return Path("")
