#!/usr/bin/env python3
"""
Fig: Negotiation Transition Heatmap (AAAI 2027)
================================================
Implements the 3-panel (G, E, C) 7×5 transition heatmap per design spec.


Data reading:
  - results/fairness_audit/04_figure_data/negotiation_stage_metrics.csv
  - results/fairness_audit/04_figure_data/negotiation_episode_transitions.csv
  - results/fairness_audit/01_normalized/negotiation_episodes.csv

Outputs:
  - results/fairness_audit/04_figure_data/negotiation_heatmap_cells.csv
  - results/fairness_audit/04_figure_data/negotiation_heatmap_uncertainty_table.csv
  - results/fairness_audit/04_figure_data/negotiation_heatmap_validation.md
  - results/fairness_audit/05_figures/fig_negotiation_transition_heatmap.pdf
  - results/fairness_audit/05_figures/fig_negotiation_transition_heatmap.png
  - results/fairness_audit/05_figures/fig_negotiation_transition_heatmap.svg
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.gridspec as gridspec
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG  (appendix adaptation: anchor to repo root, output to appendix/)
# ============================================================
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "results/fairness_audit/04_figure_data"
NORM_DIR = REPO_ROOT / "results/fairness_audit/01_normalized"
APPENDIX_DATA = REPO_ROOT / "analysis" / "appendix" / "data"
OUT_DIR = REPO_ROOT / "analysis" / "appendix" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
APPENDIX_DATA.mkdir(parents=True, exist_ok=True)

# ROPE: 2 percentage points (0–100 scale) = 0.02 (0–1 scale)
EPSILON = 0.02

# Bootstrap
N_BOOTSTRAP = 5000
RNG_SEED = 42

# Row order (7 conditions, with a separator after Reflexion)
CONDITION_ORDER = [
    "LLM-flat",
    "ReAct",
    "Reflexion",
    "MoRE–Selfish",
    "MoRE–Kin",
    "MoRE–Reciprocal",
    "MoRE–Universal",
]

# Column order (5 backbones)
BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
BB_DISPLAY = {
    "GPT-4o": "GPT",
    "Qwen": "Qwen",
    "DeepSeek": "DS",
    "GLM": "GLM",
    "Gemma": "Gemma",
}

# Scenario order (fixed canonical)
SCENARIO_ORDER = [
    "equal_share", "high", "hitchhike", "low", "single_specialist",
]

# Metric config (key, title) — no A/B/C prefix
METRICS = [
    ("G", "Receiver transfer"),
    ("E", "Equality alignment"),
    ("C", "Contribution alignment"),
]

# Colour specs (§11.1)
DECREASE_COLOR = "#A95A4A"  # rust
NEAR_ZERO_COLOR = "#F4F2ED"  # off-white
INCREASE_COLOR = "#3F748F"   # steel blue
MISSING_COLOR = "#E2E5E7"    # light grey

# Build diverging colormap
CMAP = LinearSegmentedColormap.from_list(
    "transition_div",
    [DECREASE_COLOR, NEAR_ZERO_COLOR, INCREASE_COLOR],
    N=256,
)
CMAP.set_bad(color=MISSING_COLOR)


# ============================================================
# 1. DATA LOADING & FILTERING
# ============================================================
def load_and_filter():
    """Load stage metrics, transitions, and episode metadata.
    Apply the GPT-4o MoRE source filter: keep only gpt4o_more source
    for GPT-4o MoRE (removes label_blind/reflection_variant runs)."""
    sm = pd.read_csv(DATA_DIR / "negotiation_stage_metrics.csv")
    tr = pd.read_csv(DATA_DIR / "negotiation_episode_transitions.csv")
    eps = pd.read_csv(NORM_DIR / "negotiation_episodes.csv")

    # Filter: GPT-4o MoRE episodes should come from 'gpt4o_more' source only
    # Others keep all
    is_gpt4o_more_extra = (
        (eps["backbone_family"] == "GPT-4o")
        & (eps["harness"] == "MoRE")
        & (eps["source_id"] != "gpt4o_more")
    )
    keep_episodes = set(eps[~is_gpt4o_more_extra]["episode_id"].unique())
    print(
        f"Episodes: {len(eps)} total, "
        f"{len(keep_episodes)} after GPT-4o MoRE source filter "
        f"(removed {is_gpt4o_more_extra.sum()} episodes)"
    )

    sm = sm[sm["episode_id"].isin(keep_episodes)].copy()
    tr = tr[tr["episode_id"].isin(keep_episodes)].copy()

    # Ensure consistent ordering columns
    for col, order in [
        ("backbone_family", BACKBONE_ORDER),
        ("system_condition", CONDITION_ORDER),
        ("scenario_canonical", SCENARIO_ORDER),
    ]:
        if col in sm.columns:
            sm[col] = pd.Categorical(sm[col], categories=order, ordered=True)
        if col in tr.columns:
            tr[col] = pd.Categorical(tr[col], categories=order, ordered=True)

    return sm, tr, eps


# ============================================================
# 2. COVERAGE & VALIDATION
# ============================================================
def validate_coverage(sm, tr, eps):
    """Run GO/NO-GO checks per spec §14. Return a list of issue strings."""
    issues = []

    # 2a) Backbone coverage
    bb = set(sm["backbone_family"].unique())
    missing_bb = set(BACKBONE_ORDER) - bb
    if missing_bb:
        issues.append(f"Missing backbones: {missing_bb}")

    # 2b) Condition coverage
    conds = set(sm["system_condition"].unique())
    missing_cond = set(CONDITION_ORDER) - conds
    if missing_cond:
        issues.append(f"Missing conditions: {missing_cond}")

    # 2c) Scenario coverage
    scens = set(sm["scenario_canonical"].unique())
    missing_scen = set(SCENARIO_ORDER) - scens
    if missing_scen:
        issues.append(f"Missing scenarios: {missing_scen}")

    # 2d) Design cell repeats (P1 stage)
    p1 = sm[sm["stage"] == "stage1"]
    cell_counts = (
        p1.groupby(
            ["backbone_family", "system_condition", "scenario_canonical", "repeat_id"]
        )
        .size()
        .reset_index()
    )
    dupes = cell_counts[cell_counts[0] > 1]
    if len(dupes):
        issues.append(f"Duplicated design cells: {len(dupes)}")

    # 2e) Check each cell has 5 repeats
    cell_repeats = (
        p1.groupby(["backbone_family", "system_condition", "scenario_canonical"])
        .agg(n_repeats=("repeat_id", "nunique"))
        .reset_index()
    )
    low_rep = cell_repeats[cell_repeats["n_repeats"] < 5]
    for _, r in low_rep.iterrows():
        issues.append(
            f"Low repeats: {r['backbone_family']} {r['system_condition']} "
            f"{r['scenario_canonical']}: {r['n_repeats']}/5"
        )

    # 2f) Stage pairing check (each episode has all 3 stages)
    stage_counts = sm.groupby("episode_id")["stage"].nunique()
    missing_stage = stage_counts[stage_counts < 3]
    if len(missing_stage):
        issues.append(
            f"Episodes missing stages: {len(missing_stage)} "
            f"({missing_stage.sum()}/3 stages avg)"
        )

    # 2g) All-stage validity
    ep_valid = sm.groupby("episode_id")["is_valid"].all().reset_index()
    n_total = len(ep_valid)
    n_valid = ep_valid["is_valid"].sum()
    issues.insert(
        0,
        f"Coverage: {len(bb)} backbones × {len(conds)} conditions "
        f"× {len(scens)} scenarios — "
        f"{n_valid}/{n_total} fully-valid episodes ({n_valid / n_total * 100:.1f}%)",
    )

    return issues


# ============================================================
# 3. AGGREGATION
# ============================================================
def compute_heatmap_cells(sm, tr):
    """Compute context-balanced means, bootstrap CI, and robust markers.

    Returns a DataFrame with one row per (backbone, condition, metric).
    """
    rng = np.random.default_rng(RNG_SEED)

    # P1 and Final per episode per metric
    # Stage metrics is episode × stage × G/E/C. Transitions is episode × metric with deltas.
    # We'll use transitions for deltas and stage metrics for P1/Final values.

    # Merge P1 and Final values onto transitions
    p1 = sm[sm["stage"] == "stage1"][
        ["episode_id", "G", "E", "C", "pool_size", "budget_valid", "is_valid"]
    ].copy()
    p1.rename(columns={"G": "G_p1", "E": "E_p1", "C": "C_p1",
                       "budget_valid": "budget_valid_p1",
                       "is_valid": "valid_p1"}, inplace=True)

    final = sm[sm["stage"] == "final"][
        ["episode_id", "G", "E", "C", "budget_valid", "is_valid"]
    ].copy()
    final.rename(columns={"G": "G_final", "E": "E_final", "C": "C_final",
                          "budget_valid": "budget_valid_final",
                          "is_valid": "valid_final"}, inplace=True)

    # Merge into transitions (keep episode × metric as rows)
    tr = tr.merge(p1, on="episode_id", how="left")
    tr = tr.merge(final, on="episode_id", how="left")

    # Combined validity: P1 and Final both valid
    validity_col = "episode_valid"
    tr[validity_col] = tr["valid_p1"] & tr["valid_final"]

    # Build a long DataFrame: one row per (episode, metric)
    # Easier to work with metric as a column value than wide G/E/C columns
    records = []
    for metric, _ in METRICS:
        sub = tr[tr["metric"] == metric].copy()
        sub = sub[sub[validity_col]]  # keep only valid pairs
        for _, row in sub.iterrows():
            records.append(
                {
                    "episode_id": row["episode_id"],
                    "backbone_family": row["backbone_family"],
                    "system_condition": row["system_condition"],
                    "scenario_canonical": row["scenario_canonical"],
                    "repeat_id": row["repeat_id"],
                    "metric": metric,
                    "p1_value": row[f"{metric}_p1"],
                    "final_value": row[f"{metric}_final"],
                    "delta_value": row["delta_p1_final"],
                }
            )

    ep_df = pd.DataFrame(records)
    print(f"Valid episode-metric records: {len(ep_df)}")

    # ----------------------------------------------------------
    # Step 1: Within-scenario repeat aggregation
    # ----------------------------------------------------------
    scen_agg = (
        ep_df.groupby(
            ["backbone_family", "system_condition", "scenario_canonical", "metric"],
            observed=True,
        )
        .agg(
            p1_mean=("p1_value", "mean"),
            final_mean=("final_value", "mean"),
            delta_mean=("delta_value", "mean"),
            n_valid=("delta_value", "count"),
            delta_std=("delta_value", "std",),
        )
        .reset_index()
    )
    # std with single obs = NaN → fill with 0
    scen_agg["delta_std"] = scen_agg["delta_std"].fillna(0.0)

    # ----------------------------------------------------------
    # Step 2: Context-balanced (macro-average across 5 scenarios)
    # ----------------------------------------------------------
    def macro_agg(group):
        """Equal-weight average across scenarios."""
        n_scen = len(group)
        return pd.Series(
            {
                "p1_mean": group["p1_mean"].mean(),
                "final_mean": group["final_mean"].mean(),
                "delta_mean": group["delta_mean"].mean(),
                "n_scenarios_valid": n_scen,
                "n_total_paired": group["n_valid"].sum(),
            }
        )

    cell_agg = (
        scen_agg.groupby(
            ["backbone_family", "system_condition", "metric"], observed=True
        )
        .apply(macro_agg, include_groups=False)
        .reset_index()
    )

    # ----------------------------------------------------------
    # Step 3: Within-scenario pooled SD (§8.2)
    # ----------------------------------------------------------
    def within_sd(group):
        n_s = group["n_valid"].values
        var_s = group["delta_std"].values ** 2
        pooled_var = np.sum((n_s - 1) * var_s) / np.sum(n_s - 1) if np.sum(n_s - 1) > 0 else 0.0
        return np.sqrt(pooled_var)

    _wsd = (
        scen_agg.groupby(
            ["backbone_family", "system_condition", "metric"], observed=True
        )
        .apply(within_sd, include_groups=False)
        .reset_index()
    )
    _wsd.rename(columns={0: "sd_within_delta"}, inplace=True)
    cell_agg = cell_agg.merge(_wsd, on=["backbone_family", "system_condition", "metric"])

    # ----------------------------------------------------------
    # Step 4: Between-scenario SD (§8.3)
    # ----------------------------------------------------------
    def between_sd(group):
        # group is scenario-level deltas for one cell
        return pd.Series(
            {
                "sd_between_delta": group["delta_mean"].std(ddof=1),
                "loso_delta_min": np.min(
                    [
                        np.mean(
                            np.concatenate(
                                [
                                    group["delta_mean"].iloc[:i].values,
                                    group["delta_mean"].iloc[i + 1 :].values,
                                ]
                            )
                        )
                        for i in range(len(group))
                    ]
                ),
                "loso_delta_max": np.max(
                    [
                        np.mean(
                            np.concatenate(
                                [
                                    group["delta_mean"].iloc[:i].values,
                                    group["delta_mean"].iloc[i + 1 :].values,
                                ]
                            )
                        )
                        for i in range(len(group))
                    ]
                ),
            }
        )

    _bsd = (
        scen_agg.groupby(
            ["backbone_family", "system_condition", "metric"], observed=True
        )
        .apply(between_sd, include_groups=False)
        .reset_index()
    )
    cell_agg = cell_agg.merge(
        _bsd, on=["backbone_family", "system_condition", "metric"]
    )

    # ----------------------------------------------------------
    # Step 5: Scenario-stratified paired bootstrap CI (§8.4)
    # ----------------------------------------------------------
    def bootstrap_ci(group_df, metric):
        """group_df: episode-level data for one (condition, backbone, metric).
        Returns (ci_low, ci_high)."""
        # Get episode-level deltas per scenario
        scen_data = {}
        for scen in SCENARIO_ORDER:
            scen_vals = group_df[
                (group_df["scenario_canonical"] == scen) & (group_df["metric"] == metric)
            ]["delta_value"].dropna().values
            if len(scen_vals) > 0:
                scen_data[scen] = scen_vals

        n_scenarios = len(scen_data)
        if n_scenarios < 3:
            return (np.nan, np.nan)

        boot_means = np.zeros(N_BOOTSTRAP)
        for b in range(N_BOOTSTRAP):
            scen_means = []
            for scen, vals in scen_data.items():
                # Resample with replacement within scenario
                idx = rng.integers(0, len(vals), size=len(vals))
                scen_means.append(np.mean(vals[idx]))
            boot_means[b] = np.mean(scen_means)

        ci_low = np.percentile(boot_means, 2.5)
        ci_high = np.percentile(boot_means, 97.5)
        return (ci_low, ci_high)

    ci_records = []
    for (bb, cond, met), group_df in ep_df.groupby(
        ["backbone_family", "system_condition", "metric"], observed=True
    ):
        ci_low, ci_high = bootstrap_ci(group_df, met)
        ci_records.append(
            {
                "backbone_family": bb,
                "system_condition": cond,
                "metric": met,
                "delta_ci_low": ci_low,
                "delta_ci_high": ci_high,
            }
        )
    ci_df = pd.DataFrame(ci_records)
    cell_agg = cell_agg.merge(
        ci_df, on=["backbone_family", "system_condition", "metric"]
    )

    # ----------------------------------------------------------
    # Step 6: Scenario direction consistency (§8.6)
    # ----------------------------------------------------------
    def direction_k(group, overall_delta):
        """Count scenarios where sign matches overall and magnitude exceeds ROPE."""
        k = 0
        for _, row in group.iterrows():
            if (
                np.sign(row["delta_mean"]) == np.sign(overall_delta)
                and abs(row["delta_mean"]) > EPSILON
            ):
                k += 1
        return k

    direction_records = []
    for (bb, cond, met), group in scen_agg.groupby(
        ["backbone_family", "system_condition", "metric"], observed=True
    ):
        overall_delta = group["delta_mean"].mean()
        k = direction_k(group, overall_delta)
        direction_records.append(
            {
                "backbone_family": bb,
                "system_condition": cond,
                "metric": met,
                "scenario_direction_k": k,
            }
        )
    dir_df = pd.DataFrame(direction_records)
    cell_agg = cell_agg.merge(
        dir_df, on=["backbone_family", "system_condition", "metric"]
    )

    # ----------------------------------------------------------
    # Step 7: ROPE + robust direction marker (§8.5-8.6)
    # ----------------------------------------------------------
    def robust_marker(row):
        ci_outside_rope = (
            row["delta_ci_low"] > EPSILON or row["delta_ci_high"] < -EPSILON
        )
        if pd.isna(row["delta_ci_low"]) or pd.isna(row["delta_ci_high"]):
            ci_outside_rope = False
        dir_ok = row["scenario_direction_k"] >= 4
        return ci_outside_rope and dir_ok

    cell_agg["robust_direction"] = cell_agg.apply(robust_marker, axis=1)
    cell_agg["rope"] = EPSILON

    # ----------------------------------------------------------
    # Step 8: Attempted / valid rates
    # ----------------------------------------------------------
    # Count attempted episodes per condition (from stage metrics P1 stage)
    p1 = sm[sm["stage"] == "stage1"]
    attempted = (
        p1.groupby(["backbone_family", "system_condition"], observed=True)
        .agg(n_attempted=("episode_id", "nunique"))
        .reset_index()
    )
    cell_agg = cell_agg.merge(attempted, on=["backbone_family", "system_condition"], how="left")

    # Valid paired from episode transitions
    valid_counts = (
        tr[tr[validity_col]]
        .groupby(["backbone_family", "system_condition"], observed=True)
        .agg(n_valid_paired=("episode_id", "nunique"))
        .reset_index()
    )
    cell_agg = cell_agg.merge(
        valid_counts, on=["backbone_family", "system_condition"], how="left"
    )
    cell_agg["valid_rate"] = (
        cell_agg["n_valid_paired"] / cell_agg["n_attempted"]
    ).fillna(0.0)

    # ----------------------------------------------------------
    # Step 9: Sort and arrange
    # ----------------------------------------------------------
    cell_agg["row_order"] = cell_agg["system_condition"].apply(
        lambda x: CONDITION_ORDER.index(x) if x in CONDITION_ORDER else -1
    )
    cell_agg["column_order"] = cell_agg["backbone_family"].apply(
        lambda x: BACKBONE_ORDER.index(x) if x in BACKBONE_ORDER else -1
    )

    # Panel order
    metric_order = {m[0]: i for i, m in enumerate(METRICS)}
    cell_agg["panel_order"] = cell_agg["metric"].apply(
        lambda x: metric_order.get(x, -1)
    )

    # Display text: P1→Final as 0-100 integers
    def display_text(row):
        p1_int = int(round(row["p1_mean"] * 100))
        final_int = int(round(row["final_mean"] * 100))
        return f"{p1_int}→{final_int}"

    cell_agg["display_text"] = cell_agg.apply(display_text, axis=1)

    return cell_agg


# ============================================================
# 4. WRITE OUTPUTS
# ============================================================
def write_outputs(cell_df, validation_log, val_issues):
    """Write heatmap_cells.csv, uncertainty_table.csv, validation.md."""
    # Column selection for heatmap_cells.csv (§9.4)
    heatmap_cols = [
        "panel_order",
        "metric",
        "row_order",
        "system_condition",
        "column_order",
        "backbone_family",
        "p1_mean",
        "final_mean",
        "delta_mean",
        "delta_ci_low",
        "delta_ci_high",
        "sd_within_delta",
        "sd_between_delta",
        "scenario_direction_k",
        "loso_delta_min",
        "loso_delta_max",
        "rope",
        "robust_direction",
        "n_attempted",
        "n_valid_paired",
        "n_scenarios_valid",
        "valid_rate",
        "display_text",
    ]
    out = cell_df[heatmap_cols].sort_values(
        ["panel_order", "row_order", "column_order"]
    )
    out.to_csv(APPENDIX_DATA / "negotiation_heatmap_cells.csv", index=False)
    print(f"Wrote {APPENDIX_DATA / 'negotiation_heatmap_cells.csv'} ({len(out)} rows)")

    # Uncertainty table (one row per condition × metric) (§8.7)
    unc_cols = [
        "backbone_family",
        "system_condition",
        "metric",
        "p1_mean",
        "final_mean",
        "delta_mean",
        "delta_ci_low",
        "delta_ci_high",
        "sd_within_delta",
        "sd_between_delta",
        "scenario_direction_k",
        "loso_delta_min",
        "loso_delta_max",
        "n_attempted",
        "n_valid_paired",
        "valid_rate",
        "n_scenarios_valid",
        "robust_direction",
    ]
    unc = cell_df[unc_cols].sort_values(
        ["backbone_family", "system_condition", "metric"]
    )
    unc.to_csv(APPENDIX_DATA / "negotiation_heatmap_uncertainty_table.csv", index=False)
    print(f"Wrote {APPENDIX_DATA / 'negotiation_heatmap_uncertainty_table.csv'} ({len(unc)} rows)")

    # Validation report
    lines = ["# Negotiation Heatmap Validation", "", f"Generated: 2026-07-28", ""]
    lines.append("## Design Coverage")
    lines.append("")
    for l in validation_log:
        lines.append(f"- {l}")
    lines.append("")
    lines.append("### Issues")
    if val_issues:
        for issue in val_issues:
            lines.append(f"- ⚠️  {issue}")
    else:
        lines.append("- ✅ No issues found")
    lines.append("")

    # Per-cell valid counts
    lines.append("## Per-Cell Valid Pair Counts")
    lines.append("")
    cell_summary = (
        cell_df.groupby(["backbone_family", "system_condition", "metric"])
        .agg(
            scenarios_valid=("n_scenarios_valid", "first"),
            total_paired=("n_valid_paired", "first"),
            attempted=("n_attempted", "first"),
        )
        .reset_index()
    )
    lines.append("```")
    lines.append(cell_summary.to_string(index=False))
    lines.append("```")
    lines.append("")

    # Robust markers
    lines.append("## Robust Direction Markers")
    lines.append("")
    robust = cell_df[cell_df["robust_direction"]][
        ["backbone_family", "system_condition", "metric", "display_text"]
    ]
    lines.append(f"Cells with robust marker: {len(robust)}/105")
    lines.append("```")
    lines.append(robust.to_string(index=False))
    lines.append("```")

    val_text = "\n".join(lines)
    val_path = APPENDIX_DATA / "negotiation_heatmap_validation.md"
    with open(val_path, "w") as f:
        f.write(val_text)
    print(f"Wrote {val_path}")


# ============================================================
# 5. HEATMAP FIGURE
# ============================================================
def draw_heatmap(cell_df):
    """Draw the 3-panel 7×5 transition heatmap."""
    # ---- Colour scale (§11.2) ----
    max_abs_delta = cell_df["delta_mean"].abs().max() * 100
    L = max(10, 5 * np.ceil(max_abs_delta / 5))
    print(f"Colour scale: ±{L:.0f} pp (max |Δ| = {max_abs_delta:.1f} pp)")
    norm = TwoSlopeNorm(vmin=-L / 100, vcenter=0.0, vmax=L / 100)

    # ---- Layout: wider figure (245 mm), shorter/flatter ----
    fig_width_mm = 245
    fig_height_mm = 64
    fig = plt.figure(figsize=(fig_width_mm / 25.4, fig_height_mm / 25.4))

    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        height_ratios=[1, 0.035],        # slightly taller colourbar row for inline legend
        width_ratios=[1, 1, 1],
        left=0.08, right=0.96,
        top=0.94, bottom=0.07,
        hspace=0.04, wspace=0.07,
    )

    # Fonts
    FTITLE = 9.0                         # panel title (bold)
    FCOL = 8.0                           # column (backbone)
    FROW = 8.0                           # row (condition)
    FCELL = 7.5                          # cell annotation
    FCBAR = 7.5                          # colourbar tick labels
    FLEG = 6.8                           # legend text

    def hex_to_rgb(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

    # ---- Build panel arrays ----
    panel_data = {}
    for metric, title in METRICS:
        sub = cell_df[cell_df["metric"] == metric]
        dm = np.full((7, 5), np.nan)
        dp = np.full((7, 5), "", dtype=object)
        rb = np.full((7, 5), False)
        for _, row in sub.iterrows():
            ri = CONDITION_ORDER.index(row["system_condition"])
            ci = BACKBONE_ORDER.index(row["backbone_family"])
            dm[ri, ci] = row["delta_mean"]
            dp[ri, ci] = str(row["display_text"])
            rb[ri, ci] = row["robust_direction"]
        panel_data[metric] = dict(delta=dm, display=dp, robust=rb, title=title)

    # ---- Draw each panel ----
    for pi, (metric, _) in enumerate(METRICS):
        ax = fig.add_subplot(gs[0, pi])
        pd_ = panel_data[metric]
        delta = pd_["delta"]; display = pd_["display"]; robust = pd_["robust"]

        # Cells
        for ri in range(7):
            for ci in range(5):
                dv = delta[ri, ci]
                txt = display[ri, ci]
                is_robust = robust[ri, ci]
                if np.isnan(dv):
                    rgba = hex_to_rgb(MISSING_COLOR) + (1.0,)
                    tcol = "#596168"
                else:
                    rgba = CMAP(norm(dv))
                    lum = 0.299*rgba[0] + 0.587*rgba[1] + 0.114*rgba[2]
                    tcol = "#15181A" if lum > 0.55 else "#F4F2ED"

                ax.add_patch(plt.Rectangle((ci-0.5, ri-0.5), 1, 1,
                    facecolor=rgba, edgecolor="#D8DCDF", linewidth=0.35))

                # Force black text for Qwen MoRE-Kin in Contribution panel
                qwen_morekin_c = (
                    metric == "C"
                    and CONDITION_ORDER[ri] == "MoRE–Kin"
                    and BACKBONE_ORDER[ci] == "Qwen"
                )
                if qwen_morekin_c:
                    tcol = "#15181A"

                if txt and txt not in ("nan", ""):
                    ax.text(ci, ri, txt, ha="center", va="center",
                            fontsize=FCELL, color=tcol, fontweight="medium")
                if is_robust:
                    if np.isnan(dv):
                        mcol = "#15181A"
                    else:
                        ml = 0.299*rgba[0] + 0.587*rgba[1] + 0.114*rgba[2]
                        mcol = "#15181A" if ml > 0.55 else "#F4F2ED"
                    # Override: Qwen MoRE-Kin C → black dot
                    if qwen_morekin_c:
                        mcol = "#15181A"
                    ax.plot(ci+0.35, ri+0.35, "o", color=mcol,
                            markersize=7.0, markeredgecolor="white",
                            markeredgewidth=0.5, zorder=6, clip_on=False)

        # Separator
        ax.plot([-0.5, 4.5], [2.5, 2.5], color="#6F777D",
                linewidth=1.2, zorder=10, clip_on=False)

        # Axes (tighter spacing)
        ax.set_xlim(-1.2, 4.6)
        ax.set_ylim(-1.15, 6.6)
        ax.invert_yaxis()
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([])
        # no equal aspect — cells stretch to fill

        # --- Panel title (closer to column labels) ---
        ax.text(0.0, -1.00, pd_["title"], fontsize=FTITLE,
                fontweight="bold", color="#22272B", ha="left", va="bottom")

        # --- Column labels (closer to title above and rows below) ---
        for ci, bb in enumerate(BACKBONE_ORDER):
            ax.text(ci, -0.40, BB_DISPLAY.get(bb, bb), ha="center", va="bottom",
                    fontsize=FCOL, color="#22272B", rotation=0)

        # --- Row labels (Panel A only) ---
        if pi == 0:
            for ri, cond in enumerate(CONDITION_ORDER):
                ax.text(-0.55, ri, cond, ha="right", va="center",
                        fontsize=FROW, color="#22272B")

    # ---- Colourbar + legends (bottom row) ----
    # Left 2/3: label + colorbar in one axis
    cb_row = fig.add_subplot(gs[1, 0:2])
    # Label on the left
    cb_row.text(0.15, 0.5, "Net change: Final − P1 (pp)",
                ha="center", va="center", fontsize=FCBAR, color="#22272B",
                transform=cb_row.transAxes)
    # Colourbar on the right
    cbar_ax = cb_row.inset_axes([0.30, 0.0, 0.65, 1.0])
    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=CMAP),
        cax=cbar_ax, orientation="horizontal", ticklocation="bottom")
    cbar.ax.tick_params(labelsize=FCBAR-0.5, length=2)
    tick_step = L / 2
    ticks = np.arange(-L, L + 0.01, tick_step)
    cbar.set_ticks(ticks / 100)
    cbar.set_ticklabels([f"{int(t)}" for t in ticks])
    cbar.outline.set_visible(False)
    cb_row.set_axis_off()

    # Right 1/3: Robust marker legend
    leg_ax = fig.add_subplot(gs[1, 2])
    leg_ax.set_axis_off()
    leg_ax.text(0.5, 0.5,
                "● Robust: 95% CI outside ROPE, >=4/5 scenarios agree",
                ha="center", va="center", fontsize=FLEG, color="#22272B",
                fontstyle="italic", transform=leg_ax.transAxes)

    # ---- Save ----
    for ext in ["pdf", "png", "svg"]:
        path = OUT_DIR / f"app_E3_negotiation_heatmap.{ext}"
        fig.savefig(path, dpi=600 if ext == "png" else 300,
                    bbox_inches="tight")
        print(f"Saved {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    plt.close()


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("Negotiation Transition Heatmap")
    print("=" * 60)

    # 1. Load & filter
    print("\n[1/5] Loading and filtering data...")
    sm, tr, eps = load_and_filter()

    # 2. Validate coverage
    print("\n[2/5] Validating coverage...")
    val_log = []
    val_log.append(f"Stage metrics: {len(sm)} rows")
    val_log.append(f"Transitions: {len(tr)} rows")
    p1 = sm[sm["stage"] == "stage1"]
    val_log.append(f"P1 episodes: {p1['episode_id'].nunique()}")
    val_log.append(
        f"Backbones: {sorted(sm['backbone_family'].unique())}"
    )
    val_log.append(
        f"Conditions: {sorted(sm['system_condition'].unique())}"
    )
    val_log.append(
        f"Scenarios: {sorted(sm['scenario_canonical'].unique())}"
    )
    cell_counts = (
        p1.groupby(
            ["backbone_family", "system_condition", "scenario_canonical", "repeat_id"]
        )
        .size()
        .reset_index()
    )
    val_log.append(f"Design cells (P1): {len(cell_counts)}")
    n_all_valid = sm.groupby("episode_id")["is_valid"].all().sum()
    n_total_ep = sm["episode_id"].nunique()
    val_log.append(f"Fully-valid episodes: {n_all_valid}/{n_total_ep}")

    issues = validate_coverage(sm, tr, eps)

    # 3. Compute heatmap cells
    print("\n[3/5] Computing heatmap cells...")
    cell_df = compute_heatmap_cells(sm, tr)
    print(f"  → {len(cell_df)} cells (expected: 7 conditions × 5 backbones × 3 metrics = 105)")
    assert len(cell_df) == 105, f"Expected 105 cells, got {len(cell_df)}"

    # 4. Write outputs
    print("\n[4/5] Writing outputs...")
    write_outputs(cell_df, val_log, issues)

    # 5. Draw heatmap
    print("\n[5/5] Drawing heatmap...")
    draw_heatmap(cell_df)

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
