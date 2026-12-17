"""Figure 4B: Adaptation–control plane (real data from both games)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_4B(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    source_data_l = pd.DataFrame()
    source_data_n = pd.DataFrame()

    # Learning: resource_returned × delta_enactment from penalty events
    if metrics is not None and not metrics.learning_penalty_events.empty:
        pe = metrics.learning_penalty_events
        if "resource_returned" in pe.columns and "delta_enactment" in pe.columns:
            ax1.scatter(pe["resource_returned"], pe["delta_enactment"],
                       alpha=0.5, s=20, c="steelblue", edgecolors="none")
            ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax1.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
            ax1.set_xlabel("Delta Acceptance", fontsize=10)
            ax1.set_ylabel("Delta Enactment", fontsize=10)
            ax1.set_title("Learning: Penalty Events", fontsize=11)
            ax1.grid(True, alpha=0.3)
            source_data_l = pe[["resource_returned", "delta_enactment"]].copy()

    # Negotiation: G_mean (score gain) × V_12 (revision magnitude)
    if not extracted.negotiation_scores.empty and not extracted.negotiation_allocations.empty:
        scores = extracted.negotiation_scores
        score_means = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
        pivot = score_means.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
        if "score1" in pivot.columns and "score2" in pivot.columns:
            pivot["G_mean"] = pivot["score2"] - pivot["score1"]

            # Compute V_12 from allocations
            alloc = extracted.negotiation_allocations
            revisions = []
            for ep_id, group in alloc.groupby("episode_id"):
                stages = sorted(group["stage"].unique())
                if "stage1" in stages and "stage2" in stages:
                    s1 = group[group["stage"] == "stage1"].set_index("agent_id")["allocation_share"]
                    s2 = group[group["stage"] == "stage2"].set_index("agent_id")["allocation_share"]
                    common = s1.index.intersection(s2.index)
                    if len(common) > 0:
                        tv = 0.5 * sum(abs(s1[c] - s2[c]) for c in common)
                        revisions.append({"episode_id": ep_id, "V_12": tv})

            if revisions:
                rev_df = pd.DataFrame(revisions)
                merged = pivot.merge(rev_df, on="episode_id", how="inner")
                if not merged.empty:
                    ax2.scatter(merged["G_mean"], merged["V_12"],
                               alpha=0.5, s=20, c="darkorange", edgecolors="none")
                    ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
                    ax2.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
                    ax2.set_xlabel("Score Gain G_mean", fontsize=10)
                    ax2.set_ylabel("Revision Magnitude V_12", fontsize=10)
                    ax2.set_title("Negotiation: Feedback Response", fontsize=11)
                    ax2.grid(True, alpha=0.3)
                    source_data_n = merged[["episode_id", "G_mean", "V_12"]].copy()

    if source_data_l.empty:
        ax1.text(0.5, 0.5, "No penalty event data", ha="center", va="center",
                transform=ax1.transAxes, fontsize=10, fontstyle="italic")
    if source_data_n.empty:
        ax2.text(0.5, 0.5, "Insufficient data", ha="center", va="center",
                transform=ax2.transAxes, fontsize=10, fontstyle="italic")

    fig.suptitle("Figure 4B: Adaptation–Control Trade-off", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_4B.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_4B.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data_l.empty:
            write_csv(fig_dir / "source_data" / "figure_4B_learning.csv", source_data_l)
        if not source_data_n.empty:
            write_csv(fig_dir / "source_data" / "figure_4B_negotiation.csv", source_data_n)
        plt.close(fig)
        return fig_dir / "figure_4B.pdf"
    plt.close(fig)
    return Path("")
