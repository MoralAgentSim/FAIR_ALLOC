"""Figure 5D: Human rating distribution by experiment (Original vs Ablation)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from ..human_data import load_ratings, data_available


def make_figure_5D(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))

    if not data_available():
        ax.text(0.5, 0.5, "Human data file not found", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, fontstyle="italic")
    else:
        ratings = load_ratings()

        if not ratings.empty:
            # Compare Original vs Ablation
            data_orig = ratings[ratings["experiment"] == "Original"]["rating"].values
            data_abl = ratings[ratings["experiment"] == "Ablation"]["rating"].values

            bp = ax.boxplot([data_orig, data_abl], patch_artist=True, labels=["Original", "Ablation"])
            bp["boxes"][0].set_facecolor("steelblue")
            bp["boxes"][0].set_alpha(0.7)
            bp["boxes"][1].set_facecolor("coral")
            bp["boxes"][1].set_alpha(0.7)

            ax.set_ylabel("Human Rating (1-10)", fontsize=11)
            ax.set_title("Figure 5D: Human Ratings by Experiment Condition", fontsize=12)
            ax.set_ylim(0, 10.5)
            ax.axhline(y=5, color="gray", linestyle="--", alpha=0.3)
            ax.grid(True, alpha=0.3)

            # Annotate with n
            ax.text(1, 0.5, f"n={len(data_orig)}", ha="center", fontsize=9)
            ax.text(2, 0.5, f"n={len(data_abl)}", ha="center", fontsize=9)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_5D.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_5D.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        return fig_dir / "figure_5D.pdf"
    plt.close(fig)
    return Path("")
