"""Appendix figures: trajectories, raw distributions, diagnostics."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import BACKBONE_COLORS, FIGURE_DPI


def make_figure_appendix(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    """Generate all appendix figures."""
    if output_dir is None:
        return Path("")

    fig_dir = output_dir / "06_figures" / "appendix"
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated = []

    # A1: Learning trajectory (acceptance margin over circles) — per backbone
    if not extracted.learning_decisions.empty:
        dec = extracted.learning_decisions
        if "self_kept" in dec.columns and "macro_cycle" in dec.columns:
            fig, ax = plt.subplots(figsize=(8, 4))
            for backbone, group in dec.groupby("backbone_family"):
                means = group.groupby("macro_cycle")["self_kept"].mean()
                ax.plot(means.index, means.values, "o-", label=backbone,
                        color=BACKBONE_COLORS.get(backbone, "gray"), alpha=0.8)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax.set_xlabel("Cycle", fontsize=10)
            ax.set_ylabel("Acceptance Margin", fontsize=10)
            ax.set_title("Learning Trajectories by Backbone", fontsize=11)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            fig.savefig(fig_dir / "appendix_A1_learning_trajectories.pdf", bbox_inches="tight")
            fig.savefig(fig_dir / "appendix_A1_learning_trajectories.png", dpi=FIGURE_DPI, bbox_inches="tight")
            plt.close(fig)
            generated.append("A1_learning_trajectories")

    # A2: Score gain distribution per backbone (negotiation)
    if not extracted.negotiation_scores.empty:
        scores = extracted.negotiation_scores
        score_means = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
        pivot = score_means.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
        if "score1" in pivot.columns and "score2" in pivot.columns:
            pivot["score_gain"] = pivot["score2"] - pivot["score1"]
            # Merge with episodes for backbone
            if not extracted.negotiation_episodes.empty:
                ep = extracted.negotiation_episodes[["episode_id", "backbone_family"]].copy()
                merged = pivot.merge(ep, on="episode_id", how="inner")
                fig, ax = plt.subplots(figsize=(8, 4))
                for backbone, group in merged.groupby("backbone_family"):
                    ax.hist(group["score_gain"].dropna(), bins=15, alpha=0.4,
                            label=backbone, color=BACKBONE_COLORS.get(backbone, "gray"))
                ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
                ax.set_xlabel("Score Gain", fontsize=10)
                ax.set_ylabel("Frequency", fontsize=10)
                ax.set_title("Negotiation Score Gain Distribution", fontsize=11)
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                fig.savefig(fig_dir / "appendix_A2_score_gain_dist.pdf", bbox_inches="tight")
                fig.savefig(fig_dir / "appendix_A2_score_gain_dist.png", dpi=FIGURE_DPI, bbox_inches="tight")
                plt.close(fig)
                generated.append("A2_score_gain_dist")

    # A3: Parse/invalid rate summary
    if not extracted.parse_failures.empty:
        pf = extracted.parse_failures
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = pf["source_id"].value_counts()
        ax.bar(range(len(counts)), counts.values, color="coral", alpha=0.7)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts.index, fontsize=7, rotation=45, ha="right")
        ax.set_ylabel("Parse Failures", fontsize=10)
        ax.set_title("Data Quality: Parse Failures by Source", fontsize=11)
        ax.grid(True, alpha=0.3)
        fig.savefig(fig_dir / "appendix_A3_parse_failures.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "appendix_A3_parse_failures.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        generated.append("A3_parse_failures")

    print(f"  Appendix figures generated: {generated}")
    return fig_dir
