"""Figure 4A: Profile × behavioral contrast heatmaps."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_4A(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    source_data = pd.DataFrame()

    # Learning enactment heatmap
    if metrics is not None and not metrics.learning_profile_enactment.empty:
        le = metrics.learning_profile_enactment
        if "enactment_self" in le.columns and "allocator_profile" in le.columns:
            pivot = le.pivot_table(
                index="allocator_profile", columns="backbone_family",
                values="enactment_self", aggfunc="mean"
            )
            im1 = ax1.imshow(pivot.values, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
            ax1.set_xticks(range(len(pivot.columns)))
            ax1.set_xticklabels(pivot.columns, fontsize=8, rotation=45)
            ax1.set_yticks(range(len(pivot.index)))
            ax1.set_yticklabels(pivot.index, fontsize=8)
            ax1.set_title("Learning: Profile Enactment", fontsize=11)
            plt.colorbar(im1, ax=ax1)
            source_data = pivot.reset_index()

    # Negotiation enactment heatmap
    if metrics is not None and not metrics.negotiation_enactment.empty:
        ne = metrics.negotiation_enactment
        if "enactment_self_surplus" in ne.columns:
            # Merge with episodes for backbone info
            if not extracted.negotiation_episodes.empty:
                ep = extracted.negotiation_episodes[["episode_id", "backbone_family", "allocator_profile"]].copy()
                merged = ne.merge(ep, on="episode_id", how="left")
                if not merged.empty and "backbone_family" in merged.columns:
                    pivot2 = merged.pivot_table(
                        index="allocator_profile", columns="backbone_family",
                        values="enactment_self_surplus", aggfunc="mean"
                    )
                    im2 = ax2.imshow(pivot2.values, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
                    ax2.set_xticks(range(len(pivot2.columns)))
                    ax2.set_xticklabels(pivot2.columns, fontsize=8, rotation=45)
                    ax2.set_yticks(range(len(pivot2.index)))
                    ax2.set_yticklabels(pivot2.index, fontsize=8)
                    ax2.set_title("Negotiation: Self-Surplus", fontsize=11)
                    plt.colorbar(im2, ax=ax2)

    fig.suptitle("Figure 4A: Profile × Backbone Enactment", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_4A.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_4A.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_4A.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_4A.pdf"

    plt.close(fig)
    return Path("")
