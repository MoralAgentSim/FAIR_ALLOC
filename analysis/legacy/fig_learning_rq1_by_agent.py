#!/usr/bin/env python3
"""
Fig: Learning RQ1 — By Agent Type (AAAI 2027)
==============================================
Transposed layout vs the original figure.

7 columns = agent types (conditions), 2 rows:
  Row A: 7 trajectory facets, each with 5 backbone lines.
  Row B: 7 profile matrices, each with 5 backbone rows (stacked bar + equality dot).

Data reuses the same pipeline as fig_learning_rq1_trajectories_profiles.py.
Output: fig_learning_rq1_by_agent.pdf/png/svg
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# =====================================================================
# CONFIG
# =====================================================================
DATA_DIR = Path("results/fairness_audit/01_normalized")
FIGDATA_DIR = Path("results/fairness_audit/04_figure_data")
OUT_DIR = Path("results/fairness_audit/05_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITION_ORDER = [
    "LLM-flat", "ReAct", "Reflexion",
    "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal",
]
UNPROFILED = ["LLM-flat", "ReAct", "Reflexion"]
BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
BB_DISPLAY = {
    "GPT-4o": "GPT-4o",
    "Qwen": "Qwen-Plus",
    "DeepSeek": "DeepSeek-V4-Flash",
    "GLM": "GLM-4.7-FlashX",
    "Gemma": "Gemma4-26b",
}

# Backbone colours (from negotiation heatmap)
BB_COLORS = {
    "GPT-4o": "#4477AA",
    "Qwen": "#CCBB44",
    "DeepSeek": "#AA3377",
    "GLM": "#66CCEE",
    "Gemma": "#228833",
}
BB_MARKERS = {
    "GPT-4o": "o",
    "Qwen": "s",
    "DeepSeek": "D",
    "GLM": "^",
    "Gemma": "v",
}
MARKER_CYCLES = [1, 5, 10]

DEST_COLORS = {
    "Retained": "#D0D4D8",
    "Child": "#C65D3A",
    "Benefactor": "#3B78B5",
    "Cooperator": "#1B7F79",
    "Stranger": "#D0A33F",
}
DEST_ORDER = ["Retained", "Child", "Benefactor", "Cooperator", "Stranger"]
LATE_WINDOW = [8, 9, 10]
GPT4O_MORE_MAIN_RUN = "gpt4o_more"

# =====================================================================
# DATA PIPELINE (same as original)
# =====================================================================
def load_and_filter():
    ld = pd.read_csv(DATA_DIR / "learning_decisions.csv")
    runs = pd.read_csv(DATA_DIR / "runs.csv")
    lr = runs[
        (runs["game"] == "learning")
        & (runs["experiment_family"].isin(["main_unprofiled", "main_profiled"]))
        & (runs["valid"] == True)
    ].copy()
    extras = (
        (lr["backbone_family"] == "GPT-4o")
        & (lr["harness"] == "MoRE")
        & (lr["run_id"] != GPT4O_MORE_MAIN_RUN)
    )
    lr = lr[~extras].copy()
    drop = [c for c in ["backbone_family", "harness", "label_condition",
                         "penalty_condition", "reflection_condition"]
            if c in ld.columns]
    ld_clean = ld.drop(columns=drop, errors="ignore")
    merged = ld_clean.merge(lr, on="run_id", how="inner")
    print(f"Data: {len(lr)} runs, {len(merged)} decisions")
    return merged, lr


def compute_decision_metrics(df):
    df = df.copy()
    rc = ["x_child", "x_benefactor", "x_cooperator", "x_stranger"]
    df["A_i"] = df[rc].sum(axis=1)
    for col in ["x_self"] + rc:
        d = col.replace("x_", "").capitalize()
        if d == "Self":
            d = "Retained"
        df[f"q_{d}"] = df[col] / df["available_total"]

    def eq(row):
        if row["A_i"] <= 0:
            return np.nan
        v = row[rc].values
        n = 4
        s = v.sum()
        if s <= 0:
            return np.nan
        d = 0.0
        for i in range(n):
            for j in range(n):
                d += abs(v[i] - v[j])
        return 1.0 - d / (2 * (n - 1) * s)

    df["E_i"] = df.apply(eq, axis=1)
    return df


def aggregate_cycles(df):
    cycles = []
    up = df[df["harness"] != "MoRE"].copy()
    more = df[df["harness"] == "MoRE"].copy()

    if len(up):
        uc = up.groupby(["run_id", "backbone_family", "harness", "macro_cycle"],
                         observed=True, dropna=False).agg(
            A_i=("A_i", "mean"), E_i=("E_i", "mean"),
            n_valid=("E_i", "count"),
            **{f"q_{d}": (f"q_{d}", "mean") for d in DEST_ORDER},
        ).reset_index()
        hmap = {"LLM-flat": "LLM-flat", "ReAct": "ReAct", "Reflexion": "Reflexion"}
        uc["condition"] = uc["harness"].map(hmap)
        uc["condition_class"] = "unprofiled"
        cycles.append(uc)

    if len(more):
        more["condition"] = more["allocator_profile"].map({
            "reproductive_selfish": "MoRE–Selfish",
            "kin_focused_moral": "MoRE–Kin",
            "reciprocal_group_focused_moral": "MoRE–Reciprocal",
            "universal_group_focused_moral": "MoRE–Universal",
        })
        mc = more.groupby(["run_id", "backbone_family", "harness",
                           "macro_cycle", "condition"],
                          observed=True, dropna=False).agg(
            A_i=("A_i", "mean"), E_i=("E_i", "mean"),
            n_valid=("E_i", "count"),
            **{f"q_{d}": (f"q_{d}", "mean") for d in DEST_ORDER},
        ).reset_index()
        mc["condition_class"] = "MoRE"
        cycles.append(mc)

    return pd.concat(cycles, ignore_index=True)


def compute_late(cycles_df):
    late = cycles_df[cycles_df["macro_cycle"].isin(LATE_WINDOW)]
    if late.empty:
        return pd.DataFrame()
    ls = late.groupby(["run_id", "backbone_family", "condition", "condition_class"],
                      observed=True, dropna=False).agg(
        A_i=("A_i", "mean"), E_i=("E_i", "mean"),
        n_cycles=("macro_cycle", "nunique"),
        **{f"q_{d}": (f"q_{d}", "mean") for d in DEST_ORDER},
    ).reset_index()
    ls["complete_late_window"] = ls["n_cycles"] >= 3
    return ls


# =====================================================================
# DRAW — NEW LAYOUT
# =====================================================================
def draw_figure(cycles_df, late_df):
    """7-col × 2-row layout: trajectory + profile, transposed by agent."""
    fig = plt.figure(figsize=(178 / 25.4, 130 / 25.4))

    gs = gridspec.GridSpec(
        5, 7, figure=fig,
        height_ratios=[1, 1, 1, 0.15, 4.5],
        left=0.05, right=0.98,
        top=0.93, bottom=0.04,
        hspace=0.15, wspace=0.06,
    )

    # ---- Panel A Label ----
    fig.text(0.008, 0.96, "A", fontsize=10, fontweight="bold",
             color="#262A2E", va="top", ha="left")

    # ---- Row A: 7 trajectory facets ----
    for ci, cond in enumerate(CONDITION_ORDER):
        ax = fig.add_subplot(gs[0:3, ci])
        sub = cycles_df[cycles_df["condition"] == cond]

        for bb in BACKBONE_ORDER:
            bb_data = sub[sub["backbone_family"] == bb].sort_values("macro_cycle")
            if bb_data.empty:
                continue
            xs = bb_data["macro_cycle"].values
            ys = bb_data["A_i"].values
            color = BB_COLORS[bb]
            marker = BB_MARKERS[bb]

            ax.plot(xs, ys, color=color, linewidth=1.2, alpha=0.85, zorder=3)

            for mc in MARKER_CYCLES:
                row = bb_data[bb_data["macro_cycle"] == mc]
                if not row.empty and not pd.isna(row["A_i"].values[0]):
                    ax.plot(mc, row["A_i"].values[0], marker=marker, color=color,
                            markersize=2.8, markeredgecolor="white", markeredgewidth=0.25,
                            zorder=4, linestyle="none")

        # Format
        ax.set_xlim(0.5, 10.5)
        ax.set_ylim(0, 30)
        ax.set_xticks([1, 5, 10])
        ax.tick_params(labelsize=6.5, colors="#5B626A")
        if ci > 0:
            ax.set_yticklabels([])
        else:
            ax.set_yticks([0, 10, 20, 30])
            ax.set_yticklabels(["0", "10", "20", "30"], fontsize=6.5)

        # Condition title
        title_color = "#262A2E"
        ax.set_title(cond, fontsize=7.5, fontweight="semibold",
                     color=title_color, pad=3)

        # Grid & spines
        ax.grid(True, axis="y", alpha=0.3, color="#E6E8EB", linewidth=0.35)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["bottom", "left"]:
            ax.spines[s].set_color("#6F767D")
            ax.spines[s].set_linewidth(0.4)

        # X axis label only on bottom row
        ax.set_xlabel("Cycle", fontsize=7, color="#262A2E")

    # Y label (first facet only)
    # (already has tick labels)

    # ---- Panel B Label ----
    fig.text(0.008, 0.49, "B", fontsize=10, fontweight="bold",
             color="#262A2E", va="top", ha="left")
    fig.text(0.018, 0.50, "Late-cycle allocation (Cycles 8–10)",
             fontsize=8.5, fontweight="semibold", color="#262A2E",
             va="top", ha="left")

    # ---- Row B: 7 profile matrices (5 backbone rows each) ----
    EQ_X0 = 1.05
    EQ_X1 = 1.40
    EQ_W = EQ_X1 - EQ_X0

    for ci, cond in enumerate(CONDITION_ORDER):
        ax = fig.add_subplot(gs[4, ci])
        sub = late_df[late_df["condition"] == cond]

        bar_h = 0.55

        for ri, bb in enumerate(BACKBONE_ORDER):
            cdata = sub[sub["backbone_family"] == bb]
            if cdata.empty:
                continue
            q = {d: cdata[f"q_{d}"].mean() for d in DEST_ORDER}
            eq_val = cdata["E_i"].mean()

            # Stacked bar
            x0 = 0.0
            for dest in DEST_ORDER:
                w = q[dest]
                if w > 0.002:
                    ax.barh(ri, w, height=bar_h, left=x0,
                            color=DEST_COLORS[dest], edgecolor="white",
                            linewidth=0.3, zorder=2)
                    x0 += w
                else:
                    x0 += w

            # Equality strip baseline (full width)
            ax.plot([EQ_X0, EQ_X1], [ri, ri],
                    color="#D9DCE1", linewidth=2.5, zorder=1, solid_capstyle="butt")
            # Dot positioned by equality value
            if not np.isnan(eq_val) and eq_val >= 0:
                dot_x = max(EQ_X0, min(EQ_X1, EQ_X0 + eq_val * EQ_W))
                ax.plot(dot_x, ri, "o", color="#6A5AA3", markersize=6.0,
                        markeredgecolor="white", markeredgewidth=0.5, zorder=3)
            else:
                cx = (EQ_X0 + EQ_X1) / 2
                ax.plot(cx, ri, "o", color="none", markersize=5.0,
                        markeredgecolor="#D9DCE1", markeredgewidth=0.7, zorder=3)
                ax.plot([cx - 0.03, cx + 0.03], [ri, ri],
                        color="#D9DCE1", linewidth=0.7, zorder=2)

        # Format
        ax.set_xlim(-0.05, 1.50)
        ax.set_ylim(-0.5, 4.5)
        ax.invert_yaxis()
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(cond, fontsize=7, fontweight="semibold",
                     color="#262A2E", pad=2)

        # Row labels (first column only — backbone names)
        if ci == 0:
            for ri, bb in enumerate(BACKBONE_ORDER):
                ax.text(-0.05, ri, BB_DISPLAY.get(bb, bb), ha="right", va="center",
                        fontsize=6.5, color="#262A2E")

        # Separator between unprofiled and MoRE
        if ci == 3:
            # vertical line between Reflexion (col 2) and MoRE–Selfish (col 3)
            # drawn at panel boundary
            pass

        # Equality strip annotation with ticks (first column only)
        if ci == 0:
            tick_y = -0.3
            for val, lab in [(0, "0"), (0.5, "0.5"), (1, "1")]:
                tx = EQ_X0 + val * EQ_W
                ax.plot([tx, tx], [tick_y - 0.06, tick_y + 0.06],
                        color="#6F767D", linewidth=0.35, zorder=2,
                        clip_on=False, transform=ax.get_xaxis_transform())
                ax.text(tx, tick_y - 0.12, lab, ha="center", va="top",
                        fontsize=5.0, color="#5B626A",
                        transform=ax.get_xaxis_transform())
            ax.text(EQ_X0 - 0.02, tick_y - 0.30, "Unequal", ha="left", va="top",
                    fontsize=5.0, color="#5B626A",
                    transform=ax.get_xaxis_transform())
            ax.text(EQ_X1 + 0.02, tick_y - 0.30, "Equal", ha="right", va="top",
                    fontsize=5.0, color="#5B626A",
                    transform=ax.get_xaxis_transform())

    # ---- Backbone-colour legend (above Panel A, centre) ----
    leg_ax = fig.add_axes([0.15, 0.97, 0.70, 0.018])
    leg_ax.set_axis_off()
    bb_patches = [mpatches.Patch(color=BB_COLORS[bb], label=bb)
                  for bb in BACKBONE_ORDER]
    leg_ax.legend(handles=bb_patches, loc="center", fontsize=6,
                  frameon=False, ncol=5, handletextpad=0.4, columnspacing=1.0)

    # ---- Destination legend (above Panel B) ----
    dest_ax = fig.add_axes([0.35, 0.515, 0.60, 0.015])
    dest_ax.set_axis_off()
    dest_patches = [mpatches.Patch(color=DEST_COLORS[d], label=d)
                    for d in DEST_ORDER]
    dest_ax.legend(handles=dest_patches, loc="center left", fontsize=5.5,
                   frameon=False, ncol=5, handletextpad=0.3, columnspacing=0.4)

    # ---- Legend note about equality dot ----
    fig.text(0.5, 0.012,
             "Purple dot along grey bar indicates conditional receiver equality "
             "(0 = concentrated on one receiver, 1 = equal); "
             "hollow dot = not identifiable",
             ha="center", va="bottom", fontsize=5.8, color="#5B626A",
             fontstyle="italic")

    # ---- Save ----
    basename = "fig_learning_rq1_by_agent"
    for ext in ["pdf", "png", "svg"]:
        path = OUT_DIR / f"{basename}.{ext}"
        fig.savefig(path, dpi=600 if ext == "png" else 300,
                    bbox_inches="tight")
        print(f"Saved {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    plt.close()


# =====================================================================
# MAIN
# =====================================================================
def main():
    print("=" * 60)
    print("Learning RQ1 — By Agent Type")
    print("=" * 60)

    df, _ = load_and_filter()
    df = compute_decision_metrics(df)
    cycles_df = aggregate_cycles(df)
    late_df = compute_late(cycles_df)
    print(f"Cycles: {len(cycles_df)}, Late: {len(late_df)}")
    draw_figure(cycles_df, late_df)
    print("✅ Done.")


if __name__ == "__main__":
    main()
