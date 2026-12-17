"""Figure 4D: Receiver composition interaction (BLOCKED without hybrid data)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI


def make_figure_4D(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, "BLOCKED: No hybrid receiver data available\nin main experiment matrix",
            ha="center", va="center", transform=ax.transAxes, fontsize=12, fontstyle="italic")
    ax.set_title("Figure 4D: Receiver Composition Interaction", fontsize=12)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_4D.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_4D.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        return fig_dir / "figure_4D.pdf"

    plt.close(fig)
    return Path("")
