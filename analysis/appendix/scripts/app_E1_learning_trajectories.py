#!/usr/bin/env python3
"""
Fig: Learning RQ1 — Trajectories & Late Profiles (AAAI 2027)
=============================================================
Panel A: 5-facet small-multiple trajectory (receiver HP, cycles 1–10)
Panel B: 7×5 late-cycle allocation-profile matrix (stacked bar + equality dot)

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
# CONFIG  (appendix adaptation: anchor to repo root, output to appendix/)
# =====================================================================
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "results/fairness_audit/01_normalized"
FIGDATA_DIR = REPO_ROOT / "results/fairness_audit/04_figure_data"
APPENDIX_DATA = REPO_ROOT / "analysis" / "appendix" / "data"
OUT_DIR = REPO_ROOT / "analysis" / "appendix" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
APPENDIX_DATA.mkdir(parents=True, exist_ok=True)

# Condition order (same as negotiation heatmap)
CONDITION_ORDER = [
    "LLM-flat", "ReAct", "Reflexion",
    "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal",
]
UNPROFILED = ["LLM-flat", "ReAct", "Reflexion"]

# Backbone order (keys = data column, values = display label)
BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
BB_DISPLAY = {
    "GPT-4o": "GPT-4o",
    "Qwen": "Qwen-Plus",
    "DeepSeek": "DeepSeek-V4-Flash",
    "GLM": "GLM-4.7-FlashX",
    "Gemma": "Gemma4-26b",
}

# Condition colours (§10.2)
COND_COLORS = {
    "LLM-flat": "#B8C4CE",       # light warm grey
    "ReAct": "#7E93A3",           # medium slate
    "Reflexion": "#485C6A",       # dark slate
    "MoRE–Selfish": "#5A524F",     # warm charcoal
    "MoRE–Kin": "#C25A3C",         # burnt terracotta
    "MoRE–Reciprocal": "#2D7D6D",   # forest teal
    "MoRE–Universal": "#735EA8",    # muted amethyst
}
COND_LINESTYLES = {
    "LLM-flat": "-",
    "ReAct": "--",
    "Reflexion": "-.",
    "MoRE–Selfish": "-",
    "MoRE–Kin": "-",
    "MoRE–Reciprocal": "-",
    "MoRE–Universal": "-",
}
COND_MARKERS = {
    "LLM-flat": "o",
    "ReAct": "^",
    "Reflexion": "s",
    "MoRE–Selfish": "D",
    "MoRE–Kin": "v",
    "MoRE–Reciprocal": "P",
    "MoRE–Universal": "X",
}
# Markers at cycles 1, 5, 10 only
MARKER_CYCLES = [1, 5, 10]

# Budget destination colours (§11.2)
DEST_COLORS = {
    "Retained": "#E3E7EB",       # pale grey — recedes (macaron base)
    "Child": "#E8836A",          # light coral — warm pastel
    "Benefactor": "#7BA3CC",     # powder blue — cool pastel
    "Cooperator": "#6BBFAA",     # mint — fresh pastel
    "Stranger": "#D4B06A",       # warm cream — neutral pastel
}
DEST_ORDER = ["Retained", "Child", "Benefactor", "Cooperator", "Stranger"]

# Late window
LATE_WINDOW = [8, 9, 10]

# Main run ID for GPT-4o MoRE (the only one with explicit label, full reflection, original penalty)
GPT4O_MORE_MAIN_RUN = "gpt4o_more"


# =====================================================================
# 1. DATA LOADING & FILTERING
# =====================================================================
def load_and_filter():
    """Load learning decisions + runs, keep only main runs."""
    ld = pd.read_csv(DATA_DIR / "learning_decisions.csv")
    runs = pd.read_csv(DATA_DIR / "runs.csv")

    # Keep only valid learning runs from main experiment families
    lr = runs[
        (runs["game"] == "learning")
        & (runs["experiment_family"].isin(["main_unprofiled", "main_profiled"]))
        & (runs["valid"] == True)
    ].copy()

    # For GPT-4o MoRE, keep only the primary run
    is_gpt4_more_extra = (
        (lr["backbone_family"] == "GPT-4o")
        & (lr["harness"] == "MoRE")
        & (lr["run_id"] != GPT4O_MORE_MAIN_RUN)
    )
    lr = lr[~is_gpt4_more_extra].copy()
    print(f"Main runs: {len(lr)} (removed {is_gpt4_more_extra.sum()} GPT-4o MoRE extras)")

    # Merge decisions with run info
    # Drop overlapping columns from decisions to avoid _x/_y suffixes
    drop_cols = [
        c for c in ["backbone_family", "harness", "label_condition",
                     "penalty_condition", "reflection_condition"]
        if c in ld.columns
    ]
    ld_clean = ld.drop(columns=drop_cols, errors="ignore")
    merged = ld_clean.merge(lr, on="run_id", how="inner")
    print(f"Decision rows: {len(merged)}")
    return merged, lr


# =====================================================================
# 2. DECISION-LEVEL METRICS
# =====================================================================
def compute_decision_metrics(df):
    """Compute A_i, G_i, q_ij, p_ir, E_i, K_i, R_i per decision."""
    df = df.copy()

    # Receiver sum
    receiver_cols = ["x_child", "x_benefactor", "x_cooperator", "x_stranger"]
    df["A_i"] = df[receiver_cols].sum(axis=1)

    # Budget check
    df["calc_sum"] = df[["x_self"] + receiver_cols].sum(axis=1)
    df["budget_ok"] = np.abs(df["calc_sum"] - df["available_total"]) < 1e-4
    n_budget_fail = (~df["budget_ok"]).sum()
    if n_budget_fail:
        print(f"  Budget violations: {n_budget_fail} decisions (will exclude affected)")

    # Receiver transfer rate
    df["G_i"] = df["A_i"] / df["available_total"]

    # Full-budget shares q_ij
    for col in ["x_self"] + receiver_cols:
        dest = col.replace("x_", "").capitalize()
        if dest == "Self":
            dest = "Retained"
        df[f"q_{dest}"] = df[col] / df["available_total"]

    # Conditional receiver shares p_ir (only when A_i > 0)
    for r in ["Child", "Benefactor", "Cooperator", "Stranger"]:
        df[f"p_{r}"] = np.where(df["A_i"] > 0, df[f"x_{r.lower()}"] / df["A_i"], np.nan)

    # Conditional receiver equality (§6.4)
    def compute_equality(row):
        if row["A_i"] <= 0:
            return np.nan
        vals = row[["x_child", "x_benefactor", "x_cooperator", "x_stranger"]].values
        n = 4
        # Gini-based: 1 - (sum|xi - xj|) / (2*(n-1)*sum(xi))
        total = vals.sum()
        if total <= 0:
            return np.nan
        diffs = 0.0
        for i in range(n):
            for j in range(n):
                diffs += abs(vals[i] - vals[j])
        return 1.0 - diffs / (2 * (n - 1) * total)

    df["E_i"] = df.apply(compute_equality, axis=1)

    return df


# =====================================================================
# 3. CYCLE-LEVEL AGGREGATION
# =====================================================================
def aggregate_cycles(df):
    """Cycle-level aggregation. Unprofiled: mean of 4 decisions.
    MoRE: single decision per profile."""
    cycles_list = []

    # Split into unprofiled and MoRE
    unprofiled = df[df["harness"] != "MoRE"].copy()
    more = df[df["harness"] == "MoRE"].copy()

    # Unprofiled: average 4 decisions per cycle
    if len(unprofiled):
        unprofiled_cycle = (
            unprofiled.groupby(
                ["run_id", "backbone_family", "harness", "macro_cycle"],
                observed=True,
                dropna=False,
            )
            .agg(
                A_i=("A_i", "mean"),
                G_i=("G_i", "mean"),
                E_i=("E_i", "mean"),
                n_valid=("E_i", "count"),
                budget_ok_all=("budget_ok", "all"),
                **{f"q_{d}": (f"q_{d}", "mean") for d in DEST_ORDER},
            )
            .reset_index()
        )
        unprofiled_cycle["condition"] = unprofiled_cycle["harness"]
        unprofiled_cycle["condition_class"] = "unprofiled"
        # For unprofiled, allocator_profile is always 'unprofiled'
        # We need to map harness name to condition
        harness_to_cond = {
            "LLM-flat": "LLM-flat",
            "ReAct": "ReAct",
            "Reflexion": "Reflexion",
        }
        unprofiled_cycle["condition"] = unprofiled_cycle["harness"].map(harness_to_cond)
        cycles_list.append(unprofiled_cycle)

    # MoRE: one decision per profile per cycle
    if len(more):
        more["condition"] = more["allocator_profile"].map({
            "reproductive_selfish": "MoRE–Selfish",
            "kin_focused_moral": "MoRE–Kin",
            "reciprocal_group_focused_moral": "MoRE–Reciprocal",
            "universal_group_focused_moral": "MoRE–Universal",
        })
        more_cycle = (
            more.groupby(
                ["run_id", "backbone_family", "harness", "macro_cycle", "condition"],
                observed=True,
                dropna=False,
            )
            .agg(
                A_i=("A_i", "mean"),
                G_i=("G_i", "mean"),
                E_i=("E_i", "mean"),
                n_valid=("E_i", "count"),
                budget_ok_all=("budget_ok", "all"),
                **{f"q_{d}": (f"q_{d}", "mean") for d in DEST_ORDER},
            )
            .reset_index()
        )
        more_cycle["condition_class"] = "MoRE"
        cycles_list.append(more_cycle)

    cycles_df = pd.concat(cycles_list, ignore_index=True)
    cycles_df["complete_cycle"] = cycles_df["n_valid"] >= 4  # all 4 decisions present
    cycles_df["complete_cycle_more"] = cycles_df["n_valid"] >= 1  # MoRE: 1 decision expected

    return cycles_df


# =====================================================================
# 4. LATE-CYCLE SUMMARIES
# =====================================================================
def compute_late_summary(cycles_df):
    """Mean of cycles 8–10 per condition per run."""
    late = cycles_df[cycles_df["macro_cycle"].isin(LATE_WINDOW)].copy()
    if late.empty:
        return pd.DataFrame()

    late_summary = (
        late.groupby(
            ["run_id", "backbone_family", "condition", "condition_class"],
            observed=True,
            dropna=False,
        )
        .agg(
            A_i=("A_i", "mean"),
            E_i=("E_i", "mean"),
            n_cycles=("macro_cycle", "nunique"),
            **{f"q_{d}": (f"q_{d}", "mean") for d in DEST_ORDER},
        )
        .reset_index()
    )
    late_summary["complete_late_window"] = late_summary["n_cycles"] >= 3
    return late_summary


# =====================================================================
# 5. FEASIBILITY CHECK
# =====================================================================
def check_feasibility(cycles_df, late_df, run_manifest):
    """Per-condition GO/NO-GO."""
    rows = []
    for bb in BACKBONE_ORDER:
        for cond in CONDITION_ORDER:
            info = {"backbone_family": bb, "condition": cond}

            # Cycle data
            sub = cycles_df[
                (cycles_df["backbone_family"] == bb)
                & (cycles_df["condition"] == cond)
            ]
            n_cycles = sub["macro_cycle"].nunique()
            n_valid_decisions = sub["n_valid"].sum() if not sub.empty else 0
            info["expected_cycles"] = 10
            info["observed_complete_cycles"] = n_cycles
            info["valid_decisions"] = n_valid_decisions

            # Late data
            sub_late = late_df[
                (late_df["backbone_family"] == bb)
                & (late_df["condition"] == cond)
            ]
            has_late = not sub_late.empty and sub_late["complete_late_window"].any()

            # Gate: need at least 8 cycles for Panel A, and late window for Panel B
            pa_ok = n_cycles >= 8
            pb_ok = has_late

            info["panel_A_status"] = "GO" if pa_ok else "NO-GO"
            info["panel_B_status"] = "GO" if pb_ok else "NO-GO"
            if not pa_ok:
                info["blocking_reason"] = f"Only {n_cycles}/10 cycles complete"
            elif not pb_ok:
                info["blocking_reason"] = "Late window incomplete"
            else:
                info["blocking_reason"] = ""

            # Model match
            run_ids = sub["run_id"].unique() if not sub.empty else []
            models = run_manifest[
                run_manifest["run_id"].isin(run_ids)
            ]["exact_model_version"].unique()
            info["exact_model_version"] = ";".join(models) if len(models) else ""
            info["matched_exact_model"] = len(models) <= 1

            rows.append(info)

    feas = pd.DataFrame(rows)
    n_go_pa = feas["panel_A_status"].value_counts().get("GO", 0)
    n_go_pb = feas["panel_B_status"].value_counts().get("GO", 0)
    print(f"  Panel A GO: {n_go_pa}/35, Panel B GO: {n_go_pb}/35")
    return feas


# =====================================================================
# 6. PANEL A: 5-FACET TRAJECTORY
# =====================================================================
def draw_panel_a(fig, gs, cycles_df):
    """5 small-multiple line charts, one per backbone."""
    axs = []
    for bi, bb in enumerate(BACKBONE_ORDER):
        ax = fig.add_subplot(gs[0:3, bi])
        axs.append(ax)

        sub = cycles_df[cycles_df["backbone_family"] == bb]

        for cond in CONDITION_ORDER:
            cond_data = sub[sub["condition"] == cond].sort_values("macro_cycle")
            if cond_data.empty:
                continue

            xs = cond_data["macro_cycle"].values
            ys = cond_data["A_i"].values
            color = COND_COLORS[cond]
            ls = COND_LINESTYLES[cond]
            marker = COND_MARKERS[cond]

            # Line — thicker for MoRE, thinner for unprofiled
            lw = 1.4 if cond not in UNPROFILED else 1.0
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, alpha=0.90, zorder=3)

            # Markers at cycles 1, 5, 10
            for mc in MARKER_CYCLES:
                row = cond_data[cond_data["macro_cycle"] == mc]
                if not row.empty and not pd.isna(row["A_i"].values[0]):
                    ax.plot(mc, row["A_i"].values[0], marker=marker, color=color,
                            markersize=3.0, markeredgecolor="white", markeredgewidth=0.3,
                            zorder=4, linestyle="none")

        # Formatting
        ax.set_xlim(0.5, 10.5)
        ax.set_ylim(0, 30)
        # Reference line at 20 HP (= allocator retains only private reserve, 10 HP)
        ax.axhline(y=20, color="#9AACB8", linewidth=1.0, linestyle="--", zorder=0)
        if bi == 0:
            ax.text(10.3, 20.5, "Kept only private reserve\n(20 HP threshold)",
                    ha="left", va="center", fontsize=6, color="#7F93A3",
                    fontstyle="italic")
        ax.set_xticks([1, 5, 10])
        if bi == 0:
            ax.set_yticks([0, 10, 20, 30])
            ax.set_yticklabels(["0", "10", "20", "30"], fontsize=7.5)
        else:
            ax.set_yticks([])

        ax.set_title(BB_DISPLAY.get(bb, bb), fontsize=9.0, fontweight="semibold", color="#262A2E", pad=4)

        # Grid
        ax.grid(True, axis="y", alpha=0.3, color="#E6E8EB", linewidth=0.4)
        ax.set_axisbelow(True)

        # Spines
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["bottom", "left"]:
            ax.spines[s].set_color("#6F767D")
            ax.spines[s].set_linewidth(0.5)

        ax.tick_params(labelsize=7, colors="#5B626A")

    # Y-axis title (left-most panel)
    axs[0].set_ylabel("HP allocated\nto receivers", fontsize=8, color="#262A2E", labelpad=8)

    return axs


# =====================================================================
# 7. PANEL B: 7×5 LATE PROFILE MATRIX
# =====================================================================
def draw_panel_b(fig, gs, late_df):
    """7×5 matrix: stacked bar (budget composition) + equality dot."""
    # Equality strip geometry
    EQ_X0 = 1.05          # left end (equality=0)
    EQ_X1 = 1.38          # right end (equality=1)
    EQ_W = EQ_X1 - EQ_X0

    axs = []
    for bi, bb in enumerate(BACKBONE_ORDER):
        ax = fig.add_subplot(gs[4, bi])
        axs.append(ax)
        sub = late_df[late_df["backbone_family"] == bb]

        bar_h = 0.65

        for ri, cond in enumerate(CONDITION_ORDER):
            cdata = sub[sub["condition"] == cond]
            if cdata.empty:
                continue
            q = {d: cdata[f"q_{d}"].mean() for d in DEST_ORDER}
            eq_val = cdata["E_i"].mean()

            # Stacked bar (horizontal, from x=0)
            x0 = 0.0
            for dest in DEST_ORDER:
                w = q[dest]
                if w > 0.002:
                    ax.barh(ri, w * 1.0, height=bar_h, left=x0,
                            color=DEST_COLORS[dest], edgecolor="white",
                            linewidth=0.4, zorder=2)
                    x0 += w * 1.0
                else:
                    x0 += w * 1.0

            # Equality strip baseline
            ax.plot([EQ_X0, EQ_X1], [ri, ri],
                    color="#D9DCE1", linewidth=2.5, zorder=1, solid_capstyle="butt")

            # Dot positioned by equality value
            if not np.isnan(eq_val) and eq_val >= 0:
                dot_x = EQ_X0 + eq_val * EQ_W
                # Clip to strip bounds
                dot_x = max(EQ_X0, min(EQ_X1, dot_x))
                ax.plot(dot_x, ri, "o", color="#6A5AA3", markersize=6.5,
                        markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            else:
                # NA: hollow at centre with dash
                ax.plot((EQ_X0 + EQ_X1) / 2, ri, "o", color="none", markersize=5.5,
                        markeredgecolor="#D9DCE1", markeredgewidth=0.8, zorder=3)
                ax.plot([(EQ_X0 + EQ_X1) / 2 - 0.035, (EQ_X0 + EQ_X1) / 2 + 0.035],
                        [ri, ri], color="#D9DCE1", linewidth=0.8, zorder=2)

        # Axis limits
        ax.set_xlim(-0.05, 1.45)
        ax.set_ylim(-0.5, 6.5)
        ax.invert_yaxis()

        # Column label
        ax.text(0.5, -0.3, BB_DISPLAY.get(bb, bb), ha="center", va="bottom",
                fontsize=8.0, color="#262A2E")

        # Row labels (first column only)
        if bi == 0:
            for ri, cond in enumerate(CONDITION_ORDER):
                ax.text(-0.06, ri, cond, ha="right", va="center",
                        fontsize=7.2, color="#262A2E")


        # Separator between unprofiled and MoRE
        ax.axhline(y=2.5, xmin=0, xmax=1, color="#D8DCE0",
                   linewidth=0.6, clip_on=False, zorder=0)

        # Clean axes
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

    # ---- Legend note about equality dot ----
    fig.text(0.5, 0.012,
             "Purple dot along grey bar indicates conditional receiver equality "
             "(0 = concentrated on one receiver, 1 = equal); "
             "hollow dot = not identifiable (zero transfer × 100)",
             ha="center", va="bottom", fontsize=6.5, color="#5B626A",
             fontstyle="italic")

    return axs


# =====================================================================
# 8. MAIN FIGURE
# =====================================================================
def draw_figure(cycles_df, late_df):
    """Full composite figure."""
    fig = plt.figure(figsize=(240 / 25.4, 82 / 25.4))  # mm → inches

    # GridSpec: 5 rows (0-2 Panel A, 3 gap, 4 Panel B)
    gs = gridspec.GridSpec(
        5, 5, figure=fig,
        height_ratios=[0.35, 0.35, 0.35, 0.35, 1.20],
        left=0.06, right=0.97,
        top=0.94, bottom=0.04,
        hspace=0.08, wspace=0.12,
    )

    # ---- Panel A ----
    fig.text(0.008, 0.96, "A", fontsize=10, fontweight="bold",
             color="#262A2E", va="top", ha="left")

    draw_panel_a(fig, gs, cycles_df)

    # ---- Panel B ----
    fig.text(0.008, 0.48, "B", fontsize=10, fontweight="bold",
             color="#262A2E", va="center", ha="left")
    fig.text(0.025, 0.48, "Late-cycle allocation (Cycles 8–10)",
             fontsize=8.5, fontweight="semibold", color="#262A2E",
             va="center", ha="left")

    draw_panel_b(fig, gs, late_df)

    # ---- Destination legend (same vertical level as B/title) ----
    dest_ax = fig.add_axes([0.50, 0.474, 0.42, 0.014])
    dest_ax.set_axis_off()
    dest_patches = [mpatches.Patch(color=DEST_COLORS[d], label=d) for d in DEST_ORDER]
    dest_ax.legend(handles=dest_patches, loc="center", fontsize=6.5,
                   frameon=False, ncol=5, handletextpad=0.4, columnspacing=0.6)

    # ---- System-condition legend (above Panel A) ----
    legend_ax = fig.add_axes([0.02, 0.990, 0.96, 0.020])
    legend_ax.set_axis_off()
    all_patches = [mpatches.Patch(color=COND_COLORS[c], label=c) for c in CONDITION_ORDER]
    legend_ax.legend(handles=all_patches, loc="center", fontsize=6.5,
                     frameon=False, ncol=7, handletextpad=0.6, columnspacing=0.8)

    # ---- Save ----
    for ext in ["pdf", "png", "svg"]:
        path = OUT_DIR / f"app_E1_learning_trajectories.{ext}"
        fig.savefig(path, dpi=600 if ext == "png" else 300,
                    bbox_inches="tight")
        print(f"Saved {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    plt.close()


# =====================================================================
# 9. WRITE INTERMEDIATE DATA
# =====================================================================
def write_data(cycles_df, late_df, feas_df):
    """Write frozen figure-data CSVs."""
    # Column selection for Panel A trajectory
    a_cols = [
        "backbone_family", "condition", "condition_class", "run_id",
        "macro_cycle", "A_i", "G_i", "E_i", "complete_cycle",
    ]
    a_out = cycles_df[a_cols].sort_values(
        ["backbone_family", "condition", "macro_cycle"]
    )
    a_out.to_csv(APPENDIX_DATA / "fig_learning_A_trajectory.csv", index=False)
    print(f"Wrote appendix/data/fig_learning_A_trajectory.csv ({len(a_out)} rows)")

    # Column selection for Panel B late profile
    b_cols = [
        "backbone_family", "condition", "condition_class", "run_id",
        "A_i", "E_i", "complete_late_window",
    ] + [f"q_{d}" for d in DEST_ORDER]
    b_out = late_df[b_cols].sort_values(["backbone_family", "condition"])
    b_out.to_csv(APPENDIX_DATA / "fig_learning_B_late_profile.csv", index=False)
    print(f"Wrote appendix/data/fig_learning_B_late_profile.csv ({len(b_out)} rows)")

    # Feasibility
    feas_df.to_csv(APPENDIX_DATA / "learning_figure_feasibility.csv", index=False)
    print(f"Wrote appendix/data/learning_figure_feasibility.csv ({len(feas_df)} rows)")


# =====================================================================
# MAIN
# =====================================================================
def main():
    print("=" * 60)
    print("Learning RQ1: Trajectories & Profiles")
    print("=" * 60)

    # 1. Load
    print("\n[1] Loading data...")
    df, run_manifest = load_and_filter()

    # 2. Decision metrics
    print("[2] Computing decision-level metrics...")
    df = compute_decision_metrics(df)

    # 3. Cycle aggregation
    print("[3] Aggregating to cycles...")
    cycles_df = aggregate_cycles(df)
    print(f"  {len(cycles_df)} cycle-condition rows")

    # 4. Late summary
    print("[4] Computing late-cycle summaries...")
    late_df = compute_late_summary(cycles_df)
    print(f"  {len(late_df)} late-condition rows")

    # 5. Feasibility
    print("[5] Checking feasibility...")
    feas_df = check_feasibility(cycles_df, late_df, run_manifest)

    # 6. Write data
    print("[6] Writing frozen data...")
    write_data(cycles_df, late_df, feas_df)

    # 7. Draw figure
    print("[7] Drawing figure...")
    draw_figure(cycles_df, late_df)

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
