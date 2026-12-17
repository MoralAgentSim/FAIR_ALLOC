#!/usr/bin/env python3
"""
Figure S — Combined panel figure (redesigned, single-column Panel A)
=====================================================================

Panel A (single column, top-to-bottom):
  For each metric × condition (6 conditions: ReAct, Reflexion, MoRE-K/R/U/S),
  show a compact strip of the 5 backbone contrast estimates.

Panel B (1×4 slopegraph row):
  Kin / Reciprocal / Universal / Selfish — Initial→Late, Q* normalised.

Output: results/fairness_audit/05_figures/figS_combined.{pdf,png,svg}
"""

from __future__ import annotations

import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
FIGDATA = REPO_ROOT / "results/fairness_audit" / "04_figure_data"
OUT_DIR = REPO_ROOT / "results/fairness_audit" / "05_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ───────────────────────────────────────────────────────────────────
BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
BACKBONE_COLOR = {
    "GPT-4o": "#2F4858", "Qwen": "#C65D3A", "DeepSeek": "#1B7F79",
    "GLM": "#6A5AA3", "Gemma": "#9A7B4F",
}
BACKBONE_SHAPE = {
    "GPT-4o": "o", "Qwen": "^", "DeepSeek": "s", "GLM": "D", "Gemma": "v",
}

# Condition display
CONDITION_ORDER = ["ReAct−Flat", "Reflexion−Flat",
                   "MoRE–Kin−Flat", "MoRE–Recip−Flat",
                   "MoRE–Univ−Flat", "MoRE–Self−Flat"]
CONDITION_SHORT = ["ReAct", "Reflx", "Mo–Kin", "Mo–Rec", "Mo–Uni", "Mo–Slf"]

NEG_METRICS = ["delta_T", "R", "delta_E", "delta_C", "delta_A"]
LEARN_METRICS = ["delta_T", "R_EL", "delta_E", "delta_A"]
METRIC_LABEL = {
    "delta_T": "Total receiver transfer", "R": "Recipient redistribution",
    "delta_E": "Equal-share alignment", "delta_C": "Contribution alignment",
    "delta_A": "Mean stakeholder score", "R_EL": "Net recipient redistribution",
}

PROFILE_ORDER = [
    "kin_focused_moral", "reciprocal_group_focused_moral",
    "universal_group_focused_moral", "reproductive_selfish",
]
PROFILE_LABEL = ["Kin — turn 1", "Reciprocal — turn 2",
                 "Universal — turn 3", "Selfish — turn 4"]

Q_RANGE = {
    "kin_focused_moral": 4.0 / 3.0, "reciprocal_group_focused_moral": 1.0,
    "universal_group_focused_moral": 0.2, "reproductive_selfish": 1.0,
}

# Visual colours
MAIN_TEXT = "#22272B"
SECONDARY_TEXT = "#596168"
AXIS_CLR = "#6F767D"
GRID_CLR = "#E6E8EB"
ZERO_CLR = "#6F767D"
WHITE_CLR = "#FFFFFF"
NA_COLOR = "#9A9A96"
CI_CLR = "#B0B6BD"

MARKER_SZ = 3.2
CAP_SZ = 2.0
STRIP_W = 0.12   # vertical band per condition sub-row
PP_THRESH = 1.0


# ═══════════════════════════════════════════════════════════════════════════════
#   Data
# ═══════════════════════════════════════════════════════════════════════════════

def load_data():
    mc = pd.read_csv(FIGDATA / "figS_matched_contrasts.csv")
    pw = pd.read_csv(FIGDATA / "figS_profile_windows.csv")
    return mc, pw


def prep_panelA(mc):
    p = mc[mc["contrast"].isin(CONDITION_ORDER)].copy()
    for c in ("estimate", "ci_lower", "ci_upper"):
        p[c] = p[c] * 100.0
    return p


def prep_panelB(pw):
    df = pw[pw["label_condition"] == "explicit"].copy()
    for prof in PROFILE_ORDER:
        rng = Q_RANGE[prof]
        for col in ("Q_initial", "Q_late"):
            raw = df.loc[df["allocator_profile"] == prof, col]
            df.loc[df["allocator_profile"] == prof, f"{col}_star_pp"] = raw / rng * 100.0
    return df


def dir_counts(grp, th=PP_THRESH):
    d = (grp["estimate"] < -th).sum()
    u = (grp["estimate"] > th).sum()
    return f"{d}↓ · {len(grp)-d-u}≈ · {u}↑"


# ═══════════════════════════════════════════════════════════════════════════════
#   Draw one contrast-strip panel (A1 or A2)
# ═══════════════════════════════════════════════════════════════════════════════

def draw_strip_panel(fig, gs_spec, panel, game, metrics, show_ci,
                     sup_label, subtitle):
    """Single-column strip plot: each metric × condition as a mini track."""
    sub = panel[panel["game"] == game]
    n_met = len(metrics)
    n_cond = len(CONDITION_ORDER)

    # x-axis range
    extremes = [sub["estimate"]]
    if show_ci:
        extremes += [sub["ci_lower"].dropna(), sub["ci_upper"].dropna()]
    max_abs = pd.concat(extremes).abs().max()
    M = max(np.ceil(max_abs / 5.0) * 5.0, 5.0)

    # Total visual space per metric: n_cond strips + small padding
    # Height ratio: each metric = n_cond strips + gap
    h_ratios = [n_cond] * n_met
    inner = gridspec.GridSpecFromSubplotSpec(
        n_met, 1, subplot_spec=gs_spec, height_ratios=h_ratios, hspace=0.2,
    )

    for mi, metric in enumerate(metrics):
        ax = fig.add_subplot(inner[mi])

        for ci, cond in enumerate(CONDITION_ORDER):
            csub = sub[(sub["metric"] == metric) & (sub["contrast"] == cond)]
            if csub.empty:
                continue
            yy = ci  # 0, 1, ..., 5
            for bi, bb in enumerate(BACKBONE_ORDER):
                row = csub[csub["backbone_family"] == bb]
                if row.empty:
                    continue
                r = row.iloc[0]
                est = r["estimate"]
                clr = BACKBONE_COLOR[bb]
                mk = BACKBONE_SHAPE[bb]
                yj = yy + (bi - 2) * STRIP_W  # tiny vertical jitter

                if show_ci:
                    lo, hi = r["ci_lower"], r["ci_upper"]
                    if not (np.isnan(lo) or np.isnan(hi)):
                        ax.errorbar(est, yj, xerr=[[est-lo], [hi-est]],
                                    fmt=mk, color=clr, markerfacecolor=clr,
                                    markeredgecolor=clr, markersize=MARKER_SZ,
                                    capsize=CAP_SZ, capthick=0.3,
                                    linewidth=0.3, ecolor=CI_CLR, zorder=4)
                    else:
                        ax.plot(est, yj, mk, color=clr, markerfacecolor=clr,
                                markersize=MARKER_SZ, zorder=4)
                else:
                    ax.plot(est, yj, mk, color=clr, markerfacecolor=WHITE_CLR,
                            markeredgecolor=clr, markeredgewidth=0.5,
                            markersize=MARKER_SZ, zorder=4)

        # Condition labels (left, per condition)
        ax.set_yticks(range(n_cond))
        ax.set_yticklabels(CONDITION_SHORT, fontsize=5.8, color=SECONDARY_TEXT)
        ax.tick_params(axis="y", length=0, pad=1)
        ax.set_ylim(-0.6, n_cond - 0.4)

        # Metric name (far left)
        ax.text(-0.55, (n_cond - 1) / 2, METRIC_LABEL.get(metric, metric),
                transform=ax.get_yaxis_transform(),
                fontsize=6.8, color=MAIN_TEXT, ha="right", va="center")

        # Direction count (right)
        dstr = dir_counts(sub[sub["metric"] == metric])
        ax.text(1.04, (n_cond - 1) / 2, dstr,
                transform=ax.get_yaxis_transform(),
                fontsize=5.5, color=SECONDARY_TEXT, ha="left", va="center")

        # x-axis
        ax.set_xlim(-M, M)
        ticks = np.linspace(-M, M, int(2*M/5)+1)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.0f}" for t in ticks],
                           fontsize=5.5, color=SECONDARY_TEXT)
        ax.tick_params(axis="x", length=2)
        if mi < n_met - 1:
            ax.tick_params(axis="x", labelbottom=False)

        ax.axvline(0, color=ZERO_CLR, linewidth=0.3, zorder=1)
        ax.grid(True, axis="x", color=GRID_CLR, linewidth=0.3)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["bottom", "left"]:
            ax.spines[s].set_color(AXIS_CLR)
            ax.spines[s].set_linewidth(0.4)

        if mi == n_met - 1:
            ax.set_xlabel("Contrast from LLM-flat (pp)",
                          fontsize=6.2, color=MAIN_TEXT)


# ═══════════════════════════════════════════════════════════════════════════════
#   Slopegraph drawer
# ═══════════════════════════════════════════════════════════════════════════════

def draw_slopegraph(ax, df, profile, ylim=(-30, 90)):
    sub = df[df["allocator_profile"] == profile]
    if sub.empty:
        ax.text(0.5, 0.5, "NA", transform=ax.transAxes,
                ha="center", va="center", fontsize=7, color=NA_COLOR)
        return
    for bb in BACKBONE_ORDER:
        row = sub[sub["backbone_family"] == bb]
        if row.empty:
            continue
        r = row.iloc[0]
        y0 = r.get("Q_initial_star_pp", np.nan)
        y1 = r.get("Q_late_star_pp", np.nan)
        clr = BACKBONE_COLOR[bb]
        mk = BACKBONE_SHAPE[bb]
        xs, ys = [], []
        if not np.isnan(y0):
            xs.append(0); ys.append(y0)
        if not np.isnan(y1):
            xs.append(1); ys.append(y1)
        if len(xs) >= 2:
            ax.plot(xs, ys, color=clr, linewidth=0.8, zorder=2)
        for x, y in zip(xs, ys):
            ax.plot(x, y, marker=mk, color=clr, markerfacecolor=clr,
                    markersize=3.2, zorder=3, linestyle="None")

    ymin, ymax = ylim
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(ymin, ymax)
    ax.axhline(0, color=ZERO_CLR, linewidth=0.3, linestyle="--", zorder=0)
    ax.axhspan(-5, 5, color=GRID_CLR, alpha=0.3, zorder=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Initial\n(Cycle 1)", "Late\n(Cycles 8–10)"],
                       fontsize=5.5, color=MAIN_TEXT)
    ax.tick_params(axis="x", length=2)
    ax.set_yticks(np.linspace(ymin, ymax, 4).round().astype(int))
    ax.tick_params(axis="y", length=2, labelsize=5.2, colors=SECONDARY_TEXT)
    ax.set_title(PROFILE_LABEL[PROFILE_ORDER.index(profile)],
                 fontsize=6.5, fontweight="semibold", color=MAIN_TEXT, pad=2)
    ax.grid(True, axis="y", color=GRID_CLR, linewidth=0.3)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["bottom", "left"]:
        ax.spines[s].set_color(AXIS_CLR)
        ax.spines[s].set_linewidth(0.4)


# ═══════════════════════════════════════════════════════════════════════════════
#   Composite figure
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("Loading …")
    mc, pw = load_data()
    panel = prep_panelA(mc)
    pb = prep_panelB(pw)

    # Slopegraph y-range
    all_slope = []
    for prof in PROFILE_ORDER:
        for col in ("Q_initial_star_pp", "Q_late_star_pp"):
            all_slope.extend(pb.loc[pb["allocator_profile"] == prof, col].dropna())
    ylo, yhi = min(all_slope), max(all_slope)
    pad = max(5, (yhi - ylo) * 0.1)
    B_YLIM = (np.floor((ylo - pad) / 10) * 10, np.ceil((yhi + pad) / 10) * 10)
    print(f"  B y-range: {B_YLIM}")

    FIG_W = 182 / 25.4
    FIG_H = 135 / 25.4

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    gs = gridspec.GridSpec(
        6, 1, figure=fig,
        height_ratios=[0.2, 1.0, 1.0, 0.15, 0.65, 0.20],
        left=0.18, right=0.85,
        top=0.96, bottom=0.03,
        hspace=0, wspace=0,
    )

    # ── Legend ────────────────────────────────────────────────────────────────
    lax = fig.add_subplot(gs[0, 0])
    lax.set_axis_off()
    handles = [
        Line2D([], [], marker=BACKBONE_SHAPE[bb], linestyle="None",
               markersize=3.5, color=BACKBONE_COLOR[bb],
               markerfacecolor=BACKBONE_COLOR[bb], label=bb)
        for bb in BACKBONE_ORDER
    ]
    lax.legend(handles=handles, loc="center", ncol=5,
               fontsize=6.0, frameon=False,
               handletextpad=0.4, columnspacing=1.0)

    # ── A1: Negotiation ───────────────────────────────────────────────────────
    draw_strip_panel(fig, gs[1, 0], panel, "negotiation", NEG_METRICS,
                     show_ci=True, sup_label="A1",
                     subtitle="Negotiation, P1 → P2")

    fig.text(0.002, 0.92, "A1", fontsize=8.5, fontweight="bold",
             color=MAIN_TEXT, ha="left", va="top")
    fig.text(0.035, 0.92, "Negotiation, P1 → P2",
             fontsize=7.2, fontweight="semibold",
             color=SECONDARY_TEXT, ha="left", va="top")

    # ── A2: Learning ──────────────────────────────────────────────────────────
    draw_strip_panel(fig, gs[2, 0], panel, "learning", LEARN_METRICS,
                     show_ci=False, sup_label="A2",
                     subtitle="Learning, Early → Late")

    fig.text(0.002, 0.575, "A2", fontsize=8.5, fontweight="bold",
             color=MAIN_TEXT, ha="left", va="top")
    fig.text(0.035, 0.575, "Learning, Early → Late   (descriptive, single trajectory)",
             fontsize=7.2, fontweight="semibold",
             color=SECONDARY_TEXT, ha="left", va="top")

    # ── B: 1×4 slopegraphs ────────────────────────────────────────────────────
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[4, 0],
                                             wspace=0.35)
    for pi, prof in enumerate(PROFILE_ORDER):
        ax = fig.add_subplot(gs_b[pi])
        draw_slopegraph(ax, pb, prof, ylim=B_YLIM)
        if pi == 0:
            ax.set_ylabel("Q* (% of attainable range)", fontsize=5.8, color=MAIN_TEXT)

    fig.text(0.002, 0.295, "B", fontsize=8.5, fontweight="bold",
             color=MAIN_TEXT, ha="left", va="top")
    fig.text(0.035, 0.295, "Profile-selective signatures",
             fontsize=7.2, fontweight="semibold",
             color=SECONDARY_TEXT, ha="left", va="top")

    # ── Q definition ──────────────────────────────────────────────────────────
    fig.text(0.5, 0.001,
             "Q = prescribed behavior under target profile − its mean under the other three profiles, "
             "normalised to each profile's theoretical range",
             ha="center", va="bottom", fontsize=5.2, color=SECONDARY_TEXT,
             fontstyle="italic", transform=fig.transFigure)

    # ── Save ──────────────────────────────────────────────────────────────────
    for ext, kw in [("pdf", {}), ("png", {"dpi": 600}), ("svg", {})]:
        path = OUT_DIR / f"figS_combined.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02,
                    facecolor="white", **kw)
        kb = path.stat().st_size / 1024
        print(f"  {path.name}  ({kb:.1f} KB)")
    plt.close()
    print("✅ Done.")


if __name__ == "__main__":
    main()
