"""Figure 5E: Agent–human rating association (item-level)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as scipy_stats
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from ..human_data import load_ratings, load_agent_item_scores, compute_item_summary, data_available
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_5E(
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
        agent_scores = load_agent_item_scores()
        item_summary = compute_item_summary(ratings)

        if not agent_scores.empty and not item_summary.empty:
            # Merge: drop duplicate circle/moral_type from item_summary to avoid _x/_y suffixes
            summary_for_merge = item_summary.drop(columns=["circle", "moral_type"], errors="ignore")
            merged = summary_for_merge.merge(agent_scores, on="item", how="inner")

            if not merged.empty:
                x = merged["agent_avg_score"].values
                y = merged["rating_mean"].values

                ax.scatter(x, y, s=60, c="steelblue", edgecolors="white", alpha=0.7, zorder=3)

                # Regression line
                mask = ~(np.isnan(x) | np.isnan(y))
                if mask.sum() > 2:
                    slope, intercept, r_val, p_val, _ = scipy_stats.linregress(x[mask], y[mask])
                    x_line = np.linspace(x[mask].min(), x[mask].max(), 100)
                    ax.plot(x_line, slope * x_line + intercept, "r--", alpha=0.6, linewidth=1.5)
                    ax.text(0.05, 0.95, f"r={r_val:.3f}, p={p_val:.3f}",
                            transform=ax.transAxes, fontsize=10, verticalalignment="top",
                            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

                # Perfect agreement line
                ax.plot([0, 10], [0, 10], "k:", alpha=0.3, linewidth=0.8)

                ax.set_xlabel("Agent Average Score", fontsize=11)
                ax.set_ylabel("Human Mean Rating", fontsize=11)
                ax.set_title("Figure 5E: Agent vs Human Ratings (Item-Level)", fontsize=12)
                ax.set_xlim(0, 10.5)
                ax.set_ylim(0, 10.5)
                ax.grid(True, alpha=0.3)

                source_data = merged[["item", "circle", "moral_type", "agent_avg_score", "rating_mean",
                                      "rating_sd", "n_participants"]].copy()

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_5E.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_5E.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if data_available():
            write_csv(fig_dir / "source_data" / "figure_5E.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_5E.pdf"
    plt.close(fig)
    return Path("")
