"""Figure 3D: Negotiation scenario × stage allocation."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..aliases import SCENARIO_LABELS
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_3D(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    source_data = pd.DataFrame()

    if not extracted.negotiation_allocations.empty:
        alloc = extracted.negotiation_allocations
        # Group by scenario × stage — compute mean allocation share per receiver
        # Since we don't have scenario in allocations, merge with episodes
        if not extracted.negotiation_episodes.empty:
            ep = extracted.negotiation_episodes[["episode_id", "scenario_raw"]].copy()
            merged = alloc.merge(ep, on="episode_id", how="left")

            if not merged.empty:
                means = merged.groupby(["scenario_raw", "stage", "agent_id"])["allocation_share"].mean().reset_index()
                scenarios = means["scenario_raw"].unique()
                stages = ["stage1", "stage2", "final"]

                n_scenarios = min(len(scenarios), 5)
                fig, axes = plt.subplots(1, n_scenarios, figsize=(5 * n_scenarios, 4))
                if n_scenarios == 1:
                    axes = [axes]

                for idx, scenario in enumerate(scenarios[:5]):
                    ax = axes[idx]
                    sc_data = means[means["scenario_raw"] == scenario]
                    agents = sc_data["agent_id"].unique()
                    x_pos = np.arange(len(stages))
                    width = 0.15

                    for i, agent in enumerate(agents[:5]):
                        agent_data = [sc_data[(sc_data["stage"] == s) & (sc_data["agent_id"] == agent)]["allocation_share"].values[0]
                                      if not sc_data[(sc_data["stage"] == s) & (sc_data["agent_id"] == agent)].empty else 0
                                      for s in stages]
                        ax.bar(x_pos + i * width - width * 2, agent_data, width, label=agent, alpha=0.7)

                    label = SCENARIO_LABELS.get(scenario, scenario)
                    ax.set_title(label, fontsize=9)
                    ax.set_xticks(x_pos)
                    ax.set_xticklabels(stages, fontsize=8)
                    ax.set_ylabel("Allocation Share", fontsize=8)
                    ax.legend(fontsize=6, loc="upper right")
                    ax.grid(True, alpha=0.3)

                fig.suptitle("Figure 3D: Negotiation Scenario × Stage", fontsize=13, fontweight="bold")
                plt.tight_layout()
                source_data = means

    if source_data.empty or output_dir is None:
        return Path("")

    fig_dir = output_dir / "06_figures" / "main"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "figure_3D.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "figure_3D.png", dpi=FIGURE_DPI, bbox_inches="tight")
    write_csv(fig_dir / "source_data" / "figure_3D.csv", source_data)
    plt.close(fig)
    return fig_dir / "figure_3D.pdf"
