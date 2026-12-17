"""Figure 4C: Mechanism effect forest plot."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..config import FIGURE_DPI
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_4C(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    source_data = pd.DataFrame()

    effects = []

    # Penalty effect on acceptance margin
    if not extracted.learning_decisions.empty:
        dec = extracted.learning_decisions
        if "penalty_triggered_logged" in dec.columns and "self_kept" in dec.columns:
            penalized = dec[dec["penalty_triggered_logged"] > 0]["self_kept"].dropna()
            unpenalized = dec[dec["penalty_triggered_logged"] == 0]["self_kept"].dropna()
            if len(penalized) > 0 and len(unpenalized) > 0:
                d = penalized.mean() - unpenalized.mean()
                se = np.sqrt(penalized.var() / len(penalized) + unpenalized.var() / len(unpenalized))
                effects.append({
                    "label": "Penalty → Acceptance",
                    "estimate": d, "se": se
                })

    if effects:
        df = pd.DataFrame(effects)
        y_pos = range(len(df))
        ax.errorbar(df["estimate"], y_pos, xerr=1.96 * df["se"],
                    fmt="o", capsize=5, capthick=2, markersize=8, color="steelblue")
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(df["label"], fontsize=10)
        ax.set_xlabel("Effect Size (95% CI)", fontsize=11)
        ax.set_title("Figure 4C: Mechanism Effect Forest", fontsize=12)
        ax.grid(True, alpha=0.3)
        source_data = df

    if source_data.empty:
        ax.text(0.5, 0.5, "Insufficient data for effect estimates",
                ha="center", va="center", transform=ax.transAxes)

    if output_dir is not None:
        fig_dir = output_dir / "06_figures" / "main"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "figure_4C.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "figure_4C.png", dpi=FIGURE_DPI, bbox_inches="tight")
        if not source_data.empty:
            write_csv(fig_dir / "source_data" / "figure_4C.csv", source_data)
        plt.close(fig)
        return fig_dir / "figure_4C.pdf"

    plt.close(fig)
    return Path("")
