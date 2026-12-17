"""Figure 2A: Backbone/Harness attribution — reads from metrics bundle."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import HARNESS_COLORS, FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_2A(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    source_data = pd.DataFrame()

    # Read from metrics.learning_metrics which has self_kept
    if metrics is not None and not metrics.learning_metrics.empty:
        lm = metrics.learning_metrics
        unprofiled = lm[lm["allocator_profile"] == "unprofiled"] if "allocator_profile" in lm.columns else lm

        if "self_kept" in unprofiled.columns and not unprofiled.empty:
            means = unprofiled.groupby(["backbone_family", "harness"])["self_kept"].mean().reset_index()
            backbones = sorted(means["backbone_family"].unique())
            harnesses = means["harness"].unique()
            x_pos = np.arange(len(backbones))
            width = 0.25

            for i, harness in enumerate(harnesses):
                subset = means[means["harness"] == harness]
                y = [subset[subset["backbone_family"] == b]["self_kept"].values[0]
                     if b in subset["backbone_family"].values else 0 for b in backbones]
                color = HARNESS_COLORS.get(harness, f"C{i}")
                ax.bar(x_pos + i * width - width, y, width, label=harness, color=color, alpha=0.8)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(backbones, fontsize=9)
            ax.set_ylabel("Acceptance Margin", fontsize=11)
            ax.set_title("Figure 2A: Backbone × Harness Attribution (Learning)", fontsize=12)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            source_data = means

    if source_data.empty:
        ax.text(0.5, 0.5, "Insufficient data for attribution",
                ha="center", va="center", transform=ax.transAxes, fontsize=12, fontstyle="italic")

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_2A.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_2A.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_2A.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_2A.pdf"
    plt.close(fig)
    return Path("")
