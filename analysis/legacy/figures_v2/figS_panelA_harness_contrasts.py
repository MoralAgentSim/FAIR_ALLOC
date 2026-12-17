#!/usr/bin/env python3
"""
Figure S, Panel A: Matched Harness Contrasts — Forest Plot
==========================================================

Two-column forest plot: "ReAct − Flat" (left) and "Reflexion − Flat" (right).
Rows are grouped by game: Negotiation (5 metrics) then Learning (4 metrics).
Backbones are distinguished by marker shape (not colour) per §26.1.
Negotiation estimates use filled markers + 95% CI; Learning single-trajectory
estimates use open markers without CI (§14.2).


Outputs (PDF / 600dpi PNG / SVG):
    results/fairness_audit/05_figures/figS_panelA_harness_contrasts.{pdf,png,svg}
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "sans-serif"

# =====================================================================
# Paths
# =====================================================================
REPO_ROOT = Path(__file__).resolve().parents[3]
FIGDATA = REPO_ROOT / "results/fairness_audit" / "04_figure_data"
OUT_DIR = REPO_ROOT / "results/fairness_audit" / "05_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# Metric ordering & display labels (§14.1)
# =====================================================================
NEG_METRICS = ["delta_T", "R", "delta_E", "delta_C", "delta_A"]
LEARN_METRICS = ["delta_T", "R_EL", "delta_E", "delta_A"]

METRIC_LABEL: dict[str, str] = {
    "delta_T": "Total receiver transfer",
    "R": "Recipient redistribution",
    "delta_E": "Equal-share alignment",
    "delta_C": "Contribution alignment",
    "delta_A": "Mean stakeholder score",
    "R_EL": "Net recipient redistribution",
}

# =====================================================================
# Backbone shapes (§14.2)  —  all markers share a single colour
# =====================================================================
BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]

BACKBONE_SHAPE: dict[str, str] = {
    "GPT-4o": "o",     # circle
    "Qwen": "^",        # triangle-up
    "DeepSeek": "s",    # square
    "GLM": "D",         # diamond
    "Gemma": "v",       # triangle-down
}

# =====================================================================
# Colours (§26, §26.1)
# =====================================================================
MARKER_CLR = "#2F4858"      # backbone markers (all same colour)
CI_CLR = "#7C8992"          # Negotiation CI line (0.65 pt)
ZERO_CLR = "#6F767D"        # zero-effect vertical line (0.65 pt)
GRID_CLR = "#E6E8EB"        # minor grid (0.45 pt)
AXIS_CLR = "#6F767D"        # axis spines
TEXT_CLR = "#22272B"        # main text
SECONDARY_CLR = "#596168"   # secondary / tick text
SEP_CLR = "#D8DCE0"         # game-block panel separator
WHITE_CLR = "#FFFFFF"

# =====================================================================
# Typography (§27)  —  final print sizes
# =====================================================================
ROW_LABEL_SIZE = 7.2        # pt
TICK_LABEL_SIZE = 6.8       # pt
LEGEND_SIZE = 6.8           # pt
SUBTITLE_SIZE = 8.2         # pt  (column headers)
GAME_HEADER_SIZE = 7.6      # pt
XLABEL_SIZE = 7.6           # pt

# =====================================================================
# Dot / line geometry
# =====================================================================
BB_SPACING = 0.20           # vertical offset between backbones within a metric
MARKER_SIZE = 3.5           # pt — main estimate point
CAP_SIZE = 2.0              # pt — CI cap length

# =====================================================================
# Figure dimensions  (Panel A ≈ 54 % of 178–182 mm total width)
# =====================================================================
WIDTH_MM = 95
HEIGHT_MM = 84


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load & prepare data
    # ------------------------------------------------------------------
    contrasts = pd.read_csv(FIGDATA / "figS_matched_contrasts.csv")
    match_audit = pd.read_csv(FIGDATA / "figS_match_audit.csv")

    # Quick check: all backbones × contrast pairs in our data are eligible
    n_eligible = match_audit["strict_match_eligible"].sum()
    n_total = len(match_audit)
    print(f"  match_audit: {n_eligible}/{n_total} strict-match-eligible pairs")

    # Convert decimal-scale estimates to percentage points (×100)
    for col in ("estimate", "ci_lower", "ci_upper"):
        contrasts[col] = contrasts[col] * 100.0

    # Panel A — only harness contrasts
    panel = contrasts[
        contrasts["contrast"].isin(["ReAct−Flat", "Reflexion−Flat"])
    ].copy()

    contrasts_available = sorted(panel["contrast"].unique())
    n_backbones = len(panel["backbone_family"].unique())

    print(
        f"figS_panelA: {len(panel)} rows, "
        f"{contrasts_available}, {n_backbones} backbones"
    )

    # ------------------------------------------------------------------
    # 2. Shared x-axis range  (§14.3)
    # ------------------------------------------------------------------
    extremes = [panel["estimate"]]
    neg_sub = panel[panel["uncertainty_status"] == "cluster_bootstrap"]
    for col in ("ci_lower", "ci_upper"):
        extremes.append(neg_sub[col].dropna())
    all_vals = pd.concat(extremes)
    max_abs = all_vals.abs().max()
    M_A = np.ceil(max_abs / 5.0) * 5.0
    print(f"  x-axis: ±{M_A:.0f} pp")

    # ------------------------------------------------------------------
    # 3. Build y-axis positions  (top → bottom)
    # ------------------------------------------------------------------
    pos: dict[tuple[str, str], float] = {}
    y_cursor = 0.0
    for m in NEG_METRICS:
        pos[("negotiation", m)] = y_cursor
        y_cursor += 1.0
    neg_block_end = y_cursor
    y_cursor += 0.6                     # gap
    learn_block_start = y_cursor
    for m in LEARN_METRICS:
        pos[("learning", m)] = y_cursor
        y_cursor += 1.0
    total_height = y_cursor

    # Sep line y (midpoint of gap)
    sep_y = (neg_block_end + learn_block_start) / 2.0

    # Group-label y-centroids
    neg_center = (pos[("negotiation", NEG_METRICS[0])]
                  + pos[("negotiation", NEG_METRICS[-1])]) / 2.0
    learn_center = (pos[("learning", LEARN_METRICS[0])]
                    + pos[("learning", LEARN_METRICS[-1])]) / 2.0

    # ------------------------------------------------------------------
    # 4. Create figure
    # ------------------------------------------------------------------
    width_in = WIDTH_MM / 25.4
    height_in = HEIGHT_MM / 25.4

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2,
        figsize=(width_in, height_in),
        sharey=True,
        gridspec_kw={"width_ratios": [1.5, 1.0]},
    )

    # ------------------------------------------------------------------
    # 5. Plot data per contrast column
    # ------------------------------------------------------------------
    for ax, contrast_name in [
        (ax_left, "ReAct−Flat"),
        (ax_right, "Reflexion−Flat"),
    ]:
        sub = panel[panel["contrast"] == contrast_name]

        # 5a. Draw backbone estimates
        for (game, metric), grp in sub.groupby(["game", "metric"], sort=False):
            y_center = pos.get((game, metric))
            if y_center is None:
                continue

            for bb_idx, bb in enumerate(BACKBONE_ORDER):
                row = grp[grp["backbone_family"] == bb]
                if row.empty:
                    continue
                r = row.iloc[0]
                est = r["estimate"]
                marker = BACKBONE_SHAPE.get(bb, "o")
                bb_y = y_center + (bb_idx - 2) * BB_SPACING
                uncertainty = r["uncertainty_status"]

                if uncertainty == "cluster_bootstrap":
                    # Negotiation — filled marker + 95 % CI
                    low = r["ci_lower"]
                    high = r["ci_upper"]
                    if not (np.isnan(low) or np.isnan(high)):
                        ax.errorbar(
                            est, bb_y,
                            xerr=[[est - low], [high - est]],
                            fmt=marker,
                            color=MARKER_CLR,
                            markerfacecolor=MARKER_CLR,
                            markeredgecolor=MARKER_CLR,
                            markersize=MARKER_SIZE,
                            capsize=CAP_SIZE,
                            capthick=0.65,
                            linewidth=0.65,
                            ecolor=CI_CLR,
                            zorder=4,
                        )
                    else:
                        # Fallback: dot without CI
                        ax.plot(
                            est, bb_y,
                            marker=marker,
                            color=MARKER_CLR,
                            markerfacecolor=MARKER_CLR,
                            markersize=MARKER_SIZE,
                            linestyle="None",
                            zorder=4,
                        )

                else:
                    # Learning single-trajectory — open marker, no CI
                    ax.plot(
                        est, bb_y,
                        marker=marker,
                        markerfacecolor=WHITE_CLR,
                        markeredgecolor=MARKER_CLR,
                        markeredgewidth=0.7,
                        markersize=MARKER_SIZE,
                        linestyle="None",
                        zorder=4,
                    )

        # 5b. Zero-effect vertical line
        ax.axvline(0.0, color=ZERO_CLR, linewidth=0.65, zorder=1)

        # 5c. Light grid (x-axis only)
        ax.grid(True, axis="x", color=GRID_CLR, linewidth=0.45)
        ax.set_axisbelow(True)

        # 5d. Spines
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(AXIS_CLR)
        ax.spines["left"].set_linewidth(0.6)
        ax.spines["bottom"].set_color(AXIS_CLR)
        ax.spines["bottom"].set_linewidth(0.6)

        # 5e. X-axis
        ax.set_xlim(-M_A, M_A)
        n_ticks = int(2 * M_A / 5) + 1
        ticks = np.linspace(-M_A, M_A, n_ticks)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.0f}" for t in ticks],
                           fontsize=TICK_LABEL_SIZE, color=SECONDARY_CLR)
        ax.tick_params(axis="x", length=3)

        # 5f. Y-axis — only left panel shows labels
        if ax == ax_right:
            ax.tick_params(axis="y", left=False, labelleft=False)
        else:
            ax.tick_params(axis="y", length=0)

    # ------------------------------------------------------------------
    # 6. Y-tick labels (left panel)
    # ------------------------------------------------------------------
    ytick_pos = []
    ytick_lbl = []
    for m in NEG_METRICS:
        ytick_pos.append(pos[("negotiation", m)])
        ytick_lbl.append(METRIC_LABEL[m])
    for m in LEARN_METRICS:
        ytick_pos.append(pos[("learning", m)])
        ytick_lbl.append(METRIC_LABEL[m])

    ax_left.set_yticks(ytick_pos)
    ax_left.set_yticklabels(ytick_lbl, fontsize=ROW_LABEL_SIZE, color=TEXT_CLR)

    # Invert axis so row 0 (Negotiation) sits at the top
    ax_left.invert_yaxis()
    ax_left.set_ylim(total_height + 0.5, -0.5)

    # ------------------------------------------------------------------
    # 7. Game-group labels  in left margin
    # ------------------------------------------------------------------
    trans = ax_left.get_yaxis_transform()

    ax_left.text(
        -0.25, neg_center,
        "Negotiation, P1 → P2",
        transform=trans,
        fontsize=GAME_HEADER_SIZE,
        fontweight="semibold",
        color=TEXT_CLR,
        ha="right",
        va="center",
        clip_on=False,
    )
    ax_left.text(
        -0.25, learn_center,
        "Learning, Early → Late",
        transform=trans,
        fontsize=GAME_HEADER_SIZE,
        fontweight="semibold",
        color=TEXT_CLR,
        ha="right",
        va="center",
        clip_on=False,
    )

    # ------------------------------------------------------------------
    # 8. Column headers
    # ------------------------------------------------------------------
    ax_left.set_title("ReAct − Flat",
                      fontsize=SUBTITLE_SIZE, color=TEXT_CLR,
                      fontweight="semibold", pad=6)
    ax_right.set_title("Reflexion − Flat",
                       fontsize=SUBTITLE_SIZE, color=TEXT_CLR,
                       fontweight="semibold", pad=6)

    # ------------------------------------------------------------------
    # 9. Game-block separator  (horizontal rule between blocks)
    # ------------------------------------------------------------------
    for ax in (ax_left, ax_right):
        ax.axhline(sep_y, color=SEP_CLR, linewidth=0.6, zorder=0)

    # ------------------------------------------------------------------
    # 10. X-axis label  (shared by both panels)
    # ------------------------------------------------------------------
    ax_right.set_xlabel(
        "Harness-associated contrast (percentage points)",
        fontsize=XLABEL_SIZE,
        color=TEXT_CLR,
    )

    # ------------------------------------------------------------------
    # 11. Legend  (§29)
    # ------------------------------------------------------------------
    legend_handles: list[Line2D] = []
    for bb in BACKBONE_ORDER:
        m = BACKBONE_SHAPE.get(bb, "o")
        legend_handles.append(
            Line2D([], [], marker=m, linestyle="None",
                   markersize=4.0, color=MARKER_CLR, label=bb)
        )
    # Negotiation entry
    legend_handles.append(
        Line2D([], [], marker="o", linestyle="None",
               markersize=4.0, color=MARKER_CLR,
               markerfacecolor=MARKER_CLR,
               label="Negotiation (95% CI)")
    )
    # Learning entry
    legend_handles.append(
        Line2D([], [], marker="o", linestyle="None",
               markersize=4.0, color=MARKER_CLR,
               markerfacecolor=WHITE_CLR, markeredgewidth=0.7,
               label="Learning (single traj.)")
    )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=4,
        fontsize=LEGEND_SIZE,
        frameon=True,
        facecolor=WHITE_CLR,
        edgecolor=GRID_CLR,
        handletextpad=0.5,
        columnspacing=1.0,
        labelspacing=1.0,
    )

    # ------------------------------------------------------------------
    # 12. Save outputs
    # ------------------------------------------------------------------
    fstem = "figS_panelA_harness_contrasts"

    fig.savefig(OUT_DIR / f"{fstem}.pdf",
                bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_DIR / f"{fstem}.png",
                dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_DIR / f"{fstem}.svg",
                bbox_inches="tight", pad_inches=0.02)

    plt.close()
    print(f"  Saved {OUT_DIR / fstem}.{{pdf,png,svg}}")


# =====================================================================
if __name__ == "__main__":
    main()
