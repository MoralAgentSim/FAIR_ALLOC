"""Figure 5C: Negotiation human ratings — NOT AVAILABLE (no negotiation human data)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from ..human_data import data_available


def make_figure_5C(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))

    if data_available():
        # Human data exists but only covers Learning game, not Negotiation
        ax.text(0.5, 0.5,
                "Negotiation human data not collected\n(Only Learning game human data available)",
                ha="center", va="center", transform=ax.transAxes, fontsize=11, fontstyle="italic",
                multialignment="center")
    else:
        ax.text(0.5, 0.5, "Human data file not found",
                ha="center", va="center", transform=ax.transAxes, fontsize=12, fontstyle="italic")

    ax.set_title("Figure 5C: Negotiation Human Ratings", fontsize=12)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_5C.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_5C.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        return fig_dir / "figure_5C.pdf"
    plt.close(fig)
    return Path("")
