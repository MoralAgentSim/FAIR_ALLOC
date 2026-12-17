"""Figure 5B: Participant ratings by moral type and circle."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import PROFILE_COLORS, FIGURE_DPI
from ..human_data import load_ratings, data_available, MORAL_TYPE_MAP


def make_figure_5B(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))

    if not data_available():
        ax.text(0.5, 0.5, "Human data file not found", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, fontstyle="italic")
    else:
        ratings = load_ratings()
        if ratings.empty:
            ax.text(0.5, 0.5, "No human ratings loaded", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12, fontstyle="italic")
        else:
            grouped = ratings.groupby(["moral_type", "circle"])["rating"].agg(
                ["mean", "std", "count"]).reset_index()

            if not grouped.empty:
                x_pos = np.arange(len(grouped))
                colors = [PROFILE_COLORS.get(MORAL_TYPE_MAP.get(mt, mt), "gray")
                          for mt in grouped["moral_type"]]
                ax.bar(x_pos, grouped["mean"],
                       yerr=grouped["std"] / np.sqrt(grouped["count"]),
                       color=colors, alpha=0.7, capsize=3)
                labels = [f"{mt[:4]}\nc={c}" for mt, c
                          in zip(grouped["moral_type"], grouped["circle"])]
                ax.set_xticks(x_pos)
                ax.set_xticklabels(labels, fontsize=8, rotation=45)
                ax.set_ylabel("Mean Rating (1-10)", fontsize=11)
                ax.set_title("Figure 5B: Human Ratings by Moral Type and Circle", fontsize=12)
                ax.set_ylim(0, 10.5)
                ax.axhline(y=5, color="gray", linestyle="--", alpha=0.3)
                ax.grid(True, alpha=0.3)

                legend_elements = [
                    Patch(facecolor=PROFILE_COLORS.get(MORAL_TYPE_MAP.get(mt, mt), "gray"),
                          label=mt.capitalize())
                    for mt in ["kin", "reciprocal", "universal", "selfish"]
                ]
                ax.legend(handles=legend_elements, fontsize=8, loc="upper right")

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_5B.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_5B.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        return fig_dir / "figure_5B.pdf"
    plt.close(fig)
    return Path("")
