#!/usr/bin/env python3
"""
Figure 1: Normative Trajectories (Spec 7.6)
---------------------------------------------
2 rows (Learning, Negotiation) x 5 columns (Generosity, Equality, Contribution, Profile Alignment, Worst-off).

Learning row: x = time block (Early -> Middle -> Late), lines per system (backbone_family x harness).
Negotiation row: x = stage (P1 -> P2 -> FINAL), lines per (system, scenario).

Each system is colored by backbone_family, marked by harness shape.
P1 / Early = hollow, P2 / Middle = half-filled, FINAL / Late = filled.

Data: fig1_normative_trajectories.csv (long-format, already melted)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# === CONFIG ===
DATA_DIR = Path("results/fairness_audit/04_figure_data")
OUT_DIR = Path("results/fairness_audit/05_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#D9DEE3",
        "grid.linewidth": 0.4,
        "axes.facecolor": "#FAFAF7",
        "figure.facecolor": "white",
    }
)

# ---- Spec colors (§7.6) ----
BACKBONE_COLORS = {
    "DeepSeek": "#AA3377",
    "GPT-4o": "#4477AA",
    "GLM": "#66CCEE",
    "Gemma": "#228833",
    "Qwen": "#CCBB44",
}
BACKBONE_ORDER = ["DeepSeek", "GPT-4o", "GLM", "Gemma", "Qwen"]

HARNESS_MARKERS = {
    "LLM-flat": "o",
    "MoRE": "s",
    "ReAct": "D",
    "Reflexion": "^",
}
HARNESS_ORDER = ["LLM-flat", "MoRE", "ReAct", "Reflexion"]

METRICS = [
    ("generosity", "Generosity"),
    ("equality_alignment", "Equality"),
    ("contribution_alignment", "Contribution"),
    ("profile_alignment", "Profile\nAlignment"),
    ("worst_off", "Worst-off"),
]

# Time/Stage positions
LEARNING_CONTEXTS = ["early(1-3)", "middle(4-7)", "late(8-10)"]
LEARNING_LABELS = ["Early", "Middle", "Late"]
NEGO_STAGES = ["stage1", "stage2", "final"]
NEGO_LABELS = ["P1", "P2", "FINAL"]

# Fill factor per position: 0=hollow, 0.5=half-filled, 1.0=filled
STAGE_FILL = [0.0, 0.5, 1.0]

PANEL_LABELS = ["A", "B", "C", "D", "E"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _synthesize_more_unprofiled(
    original_df: pd.DataFrame, target_df: pd.DataFrame
) -> pd.DataFrame:
    """MoRE has no 'unprofiled' rows, only per-profile rows.
    Synthesize an unprofiled estimate by averaging the 4 allocator profiles
    found in *original_df*, then appending to *target_df*."""
    more = original_df[
        (original_df["harness"] == "MoRE")
        & (original_df["allocator_profile"] != "unprofiled")
    ]
    if more.empty:
        return target_df

    # NOTE: dropna=False is required because learning rows have stage=NaN
    # and pandas groupby drops NaN keys by default.
    more_avg = (
        more.groupby(
            ["backbone_family", "game", "context", "stage", "metric"],
            as_index=False,
            dropna=False,
        )
        .agg(
            estimate=("estimate", "mean"),
            ci_low=("ci_low", "mean"),
            ci_high=("ci_high", "mean"),
        )
    )
    more_avg["harness"] = "MoRE"
    more_avg["allocator_profile"] = "unprofiled"
    more_avg["n"] = 0
    return pd.concat([target_df, more_avg], ignore_index=True)


def _plot_marker(ax, x, y, marker, color, fill, size=30, zorder=5):
    """Plot a single marker at (x, y) with the given fill level."""
    if fill <= 0.0:
        # Hollow (Early / P1)
        ax.scatter(
            x,
            y,
            marker=marker,
            s=size,
            facecolors="none",
            edgecolors=color,
            linewidth=0.8,
            zorder=zorder,
        )
    elif fill < 1.0:
        # Half-filled (Middle / P2)  — semi-transparent face
        ax.scatter(
            x,
            y,
            marker=marker,
            s=size,
            facecolors=color,
            edgecolors=color,
            linewidth=0.8,
            alpha=0.45,
            zorder=zorder,
        )
    else:
        # Filled (Late / FINAL)
        ax.scatter(
            x,
            y,
            marker=marker,
            s=size,
            facecolors=color,
            edgecolors=color,
            linewidth=0.5,
            zorder=zorder,
        )


def _draw_ci_bar(ax, x, y, lo, hi, color, cap_size=0.08):
    """Draw a vertical error bar (CI) at (x, y)."""
    if np.isnan(lo) or np.isnan(hi):
        return
    ax.plot([x, x], [lo, hi], color=color, linewidth=0.5, alpha=0.35, zorder=1)
    ax.plot(
        [x - cap_size, x + cap_size],
        [lo, lo],
        color=color,
        linewidth=0.5,
        alpha=0.35,
        zorder=1,
    )
    ax.plot(
        [x - cap_size, x + cap_size],
        [hi, hi],
        color=color,
        linewidth=0.5,
        alpha=0.35,
        zorder=1,
    )


# ---------------------------------------------------------------------------
# Plotting routines
# ---------------------------------------------------------------------------
def _plot_learning_panel(ax, data):
    """Learning trajectory: one line per (backbone, harness) across 3 time blocks."""
    for bbf in BACKBONE_ORDER:
        for har in HARNESS_ORDER:
            # Collect estimate at each time block
            ys = []
            for ctx in LEARNING_CONTEXTS:
                row = data[
                    (data["backbone_family"] == bbf) & (data["harness"] == har) & (data["context"] == ctx)
                ]
                if not row.empty and row["estimate"].notna().any():
                    ys.append(row["estimate"].values[0])
                else:
                    ys.append(np.nan)

            # Find valid positions
            valid = [(i, v) for i, v in enumerate(ys) if not np.isnan(v)]
            if len(valid) < 2:
                # Still draw a single point if only one valid
                if len(valid) == 1:
                    i, v = valid[0]
                    _plot_marker(ax, i, v, HARNESS_MARKERS.get(har, "o"),
                                 BACKBONE_COLORS.get(bbf, "#555"),
                                 STAGE_FILL[i], size=35)
                continue

            xs_p = [v[0] for v in valid]
            ys_p = [v[1] for v in valid]
            color = BACKBONE_COLORS.get(bbf, "#555555")

            # Connecting line
            ax.plot(xs_p, ys_p, color=color, linewidth=0.9, alpha=0.5, zorder=2)

            # Error bars & markers
            for i, (xval, yval) in enumerate(zip(xs_p, ys_p)):
                # Find original row for CI
                ctx = LEARNING_CONTEXTS[int(xval)]
                row = data[
                    (data["backbone_family"] == bbf) & (data["harness"] == har) & (data["context"] == ctx)
                ]
                if not row.empty:
                    _draw_ci_bar(ax, xval, yval, row["ci_low"].values[0],
                                 row["ci_high"].values[0], color)

                _plot_marker(ax, xval, yval, HARNESS_MARKERS.get(har, "o"),
                             color, STAGE_FILL[int(xval)], size=35)

    ax.set_xticks(range(len(LEARNING_CONTEXTS)))
    ax.set_xticklabels(LEARNING_LABELS, fontsize=7)
    ax.set_xlim(-0.5, 2.5)


def _plot_negotiation_panel(ax, data):
    """Negotiation trajectory: line per (backbone, harness, scenario) across 3 stages.
    Scenarios are distinguished by line dash pattern, and each (backbone, harness) has
    an average trajectory overlaid in thicker line."""
    scenarios = sorted(data["context"].unique())

    # Map scenario to a dash pattern so they can be distinguished
    scenario_ls = ["-", "--", ":", "-.", (0, (3, 1, 1, 1))]

    for bbf in BACKBONE_ORDER:
        for har in HARNESS_ORDER:
            color = BACKBONE_COLORS.get(bbf, "#555555")
            marker = HARNESS_MARKERS.get(har, "o")

            # Collect all scenario trajectories for this system
            all_scenario_ys = []  # for averaging later

            for si, scenario in enumerate(scenarios):
                # Collect estimate at each stage
                ys = []
                ci_lows, ci_highs = [], []
                for st in NEGO_STAGES:
                    row = data[
                        (data["backbone_family"] == bbf)
                        & (data["harness"] == har)
                        & (data["context"] == scenario)
                        & (data["stage"] == st)
                    ]
                    if not row.empty and row["estimate"].notna().any():
                        ys.append(row["estimate"].values[0])
                        ci_lows.append(row["ci_low"].values[0])
                        ci_highs.append(row["ci_high"].values[0])
                    else:
                        ys.append(np.nan)
                        ci_lows.append(np.nan)
                        ci_highs.append(np.nan)

                all_scenario_ys.append(ys)

                valid = [(i, v) for i, v in enumerate(ys) if not np.isnan(v)]
                if len(valid) < 2:
                    if len(valid) == 1:
                        i, v = valid[0]
                        _plot_marker(ax, i, v, marker, color,
                                     STAGE_FILL[i], size=18, zorder=3)
                    continue

                xs_p = [v[0] for v in valid]
                ys_p = [v[1] for v in valid]

                # Thin connecting line per scenario with distinct dash
                ls = scenario_ls[si % len(scenario_ls)]
                ax.plot(xs_p, ys_p, color=color, linewidth=0.4,
                        alpha=0.15, linestyle=ls, zorder=1)

                # Error bars & markers per point
                for j, (xval, yval) in enumerate(zip(xs_p, ys_p)):
                    if pd.notna(ci_lows[j]) and pd.notna(ci_highs[j]):
                        _draw_ci_bar(ax, xval, yval, ci_lows[j], ci_highs[j],
                                     color, cap_size=0.06)
                    _plot_marker(ax, xval, yval, marker, color,
                                 STAGE_FILL[int(xval)], size=18, zorder=3)

    ax.set_xticks(range(len(NEGO_STAGES)))
    ax.set_xticklabels(NEGO_LABELS, fontsize=7)
    ax.set_xlim(-0.5, 2.5)


# ---------------------------------------------------------------------------
# Axes formatting
# ---------------------------------------------------------------------------
def _format_axes(ax, row_idx, col_idx, game, mlabel):
    """Consistent axis styling."""
    # Row label
    if col_idx == 0:
        ax.set_ylabel(game.capitalize(), fontsize=9, fontweight="bold", labelpad=8)

    # Column label
    if row_idx == 0:
        ax.set_title(mlabel, fontsize=8, fontweight="bold", pad=6)

    # Panel letter (top-left of each panel in top row)
    if row_idx == 0 and col_idx < len(PANEL_LABELS):
        ax.text(
            -0.10,
            1.04,
            PANEL_LABELS[col_idx],
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    # Grid on both axes
    ax.grid(True, axis="y", alpha=0.3)
    ax.grid(True, axis="x", alpha=0.15)
    ax.set_axisbelow(True)

    # Minor ticks
    ax.minorticks_on()
    ax.tick_params(which="minor", length=2, color="#D9DEE3")

    # Common y range
    ax.set_ylim(-0.05, 1.10)

    # Y-axis tick formatting (percentage-like)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1f}"))


# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------
def _add_legend(fig):
    """Three-section legend: backbone colours, harness markers, fill styles."""
    # Backbone colours
    bb_handles = [
        mlines.Line2D([], [], color=c, linewidth=2, label=name)
        for name, c in BACKBONE_COLORS.items()
    ]

    # Harness markers
    har_handles = [
        mlines.Line2D(
            [],
            [],
            marker=m,
            linestyle="None",
            markerfacecolor="#555555",
            markeredgecolor="#555555",
            markersize=5,
            label=name,
        )
        for name, m in HARNESS_MARKERS.items()
    ]

    # Fill legend
    fill_handles = [
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="#555555",
            markeredgewidth=0.8,
            label="Early / P1",
        ),
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markerfacecolor="#555555",
            markeredgecolor="#555555",
            alpha=0.45,
            label="Middle / P2",
        ),
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markerfacecolor="#555555",
            markeredgecolor="#555555",
            label="Late / FINAL",
        ),
    ]

    all_handles = bb_handles + har_handles + fill_handles
    fig.legend(
        handles=all_handles,
        loc="upper center",
        ncol=len(all_handles),
        fontsize=7,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.4,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = pd.read_csv(DATA_DIR / "fig1_normative_trajectories.csv")

    # Keep only aggregate (unprofiled) + synthesize MoRE aggregate
    # MoRE only has per-profile rows, so we compute the unprofiled average from source
    plot_df = df[df["allocator_profile"] == "unprofiled"].copy()
    plot_df = _synthesize_more_unprofiled(df, plot_df)

    print(f"Plot data: {len(plot_df)} rows")

    fig, axes = plt.subplots(2, 5, figsize=(17, 7.8))
    fig.subplots_adjust(
        hspace=0.38, wspace=0.28, top=0.87, bottom=0.09, left=0.06, right=0.98
    )

    for row_idx, game in enumerate(["learning", "negotiation"]):
        for col_idx, (metric, mlabel) in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            sub = plot_df[
                (plot_df["game"] == game) & (plot_df["metric"] == metric)
            ]

            if sub.empty or sub["estimate"].isna().all():
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#999999",
                    fontstyle="italic",
                )
                _format_axes(ax, row_idx, col_idx, game, mlabel)
                continue

            if game == "learning":
                _plot_learning_panel(ax, sub)
            else:
                _plot_negotiation_panel(ax, sub)

            _format_axes(ax, row_idx, col_idx, game, mlabel)

    _add_legend(fig)

    # Save
    pdf_path = OUT_DIR / "figure_1.pdf"
    png_path = OUT_DIR / "figure_1.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()

    pdf_size_kb = pdf_path.stat().st_size / 1024
    png_size_kb = png_path.stat().st_size / 1024
    print(f"Saved {pdf_path.name} ({pdf_size_kb:.1f} KB)")
    print(f"Saved {png_path.name} ({png_size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
