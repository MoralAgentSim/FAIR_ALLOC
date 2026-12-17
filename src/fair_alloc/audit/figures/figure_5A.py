"""Figure 5A: Learning human ratings — item-level distribution with CI."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import PROFILE_COLORS, FIGURE_DPI
from ..human_data import load_ratings, compute_item_summary, data_available, MORAL_TYPE_MAP
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_5A(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))

    if not data_available():
        ax.text(0.5, 0.5, "Human data file not found", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, fontstyle="italic")
    else:
        ratings = load_ratings()
        summary = compute_item_summary(ratings)

        if not summary.empty:
            items = summary["item"].values
            means = summary["rating_mean"].values
            cis_low = summary["ci_low"].values
            cis_high = summary["ci_high"].values

            # Color by moral type
            colors = []
            for _, row in summary.iterrows():
                mt = row["moral_type"]
                colors.append(PROFILE_COLORS.get(MORAL_TYPE_MAP.get(mt, mt), "gray"))

            ax.errorbar(range(len(items)), means, yerr=[means - cis_low, cis_high - means],
                       fmt="o", capsize=3, capthick=1, markersize=6,
                       color="steelblue", ecolor="gray", alpha=0.7)
            # Color individual points by moral type
            for i in range(len(items)):
                ax.scatter(i, means[i], color=colors[i], s=50, zorder=5)

            ax.set_xticks(range(len(items)))
            ax.set_xticklabels([f"Q{i+1}" for i in range(len(items))], fontsize=7, rotation=45)
            ax.set_ylabel("Mean Human Rating (1-10)", fontsize=11)
            ax.set_xlabel("Questionnaire Item", fontsize=11)
            ax.set_title("Figure 5A: Learning Human Ratings (101 Participants × 24 Items)", fontsize=12)
            ax.set_ylim(0, 10.5)
            ax.axhline(y=5, color="gray", linestyle="--", alpha=0.3)
            ax.grid(True, alpha=0.3)

            # Legend for moral types
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor=PROFILE_COLORS.get(MORAL_TYPE_MAP.get(mt, mt), "gray"),
                                     label=mt.capitalize())
                               for mt in ["kin", "reciprocal", "universal", "selfish"]]
            ax.legend(handles=legend_elements, fontsize=8, loc="lower right")

            source_data = summary.copy()

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_5A.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_5A.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if data_available() and not summary.empty:
            write_csv(fig_dir / "source_data" / "figure_5A.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_5A.pdf"
    plt.close(fig)
    return Path("")

