"""Figure 3C: Penalty strength dose-response — reads from metrics bundle."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import PENALTY_COLORS, FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_3C(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    source_data = pd.DataFrame()

    # Use metrics.learning_metrics which has self_kept and self_kept
    if metrics is not None and not metrics.learning_metrics.empty:
        lm = metrics.learning_metrics
        source_data = lm.copy()

        if "penalty_condition" in lm.columns:
            penalty_groups = lm.groupby("penalty_condition")

            for ax, metric, title in [
                (ax1, "self_kept", "Acceptance Margin by Penalty"),
                (ax2, "self_kept", "Reserve Deviation by Penalty"),
            ]:
                if metric in lm.columns:
                    data = []
                    labels = []
                    colors = []
                    for name, group in sorted(penalty_groups):
                        vals = group[metric].dropna()
                        if not vals.empty:
                            data.append(vals)
                            labels.append(name)
                            colors.append(PENALTY_COLORS.get(name, "gray"))
                    if data:
                        bp = ax.boxplot(data, patch_artist=True, labels=labels)
                        for patch, color in zip(bp["boxes"], colors):
                            patch.set_facecolor(color)
                            patch.set_alpha(0.6)
                        ax.set_title(title, fontsize=10)
                        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
                        ax.grid(True, alpha=0.3)
                else:
                    ax.text(0.5, 0.5, f"'{metric}' not available", ha="center", va="center",
                            transform=ax.transAxes, fontsize=9, fontstyle="italic")

    fig.suptitle("Figure 3C: Penalty Strength Dose-Response", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_3C.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_3C.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_3C.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_3C.pdf"
    plt.close(fig)
    return Path("")
