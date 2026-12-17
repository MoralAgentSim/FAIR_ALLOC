"""
Negotiation Transition Heatmap
==============================

Complete pipeline from normalized data to the 3-panel 7x5 transition heatmap
(Figures 5A–C / AAAI 2027).

Stages
------
1.  Compute episode x stage metrics (G, E, C)
2.  Compute episode paired changes (delta)
3.  Aggregate per (condition, scenario)
4.  Context-balanced (scenario-macro-averaged) heatmap cells with bootstrap CI
5.  Plot the three aligned heatmap panels + shared colorbar
6.  Validation report

Output
------
04_figure_data/
    negotiation_stage_metrics.csv
    negotiation_episode_transitions.csv
    negotiation_scenario_transition_stats.csv
    negotiation_heatmap_cells.csv
05_figures/
    fig_negotiation_transition_heatmap.pdf
    fig_negotiation_transition_heatmap.png
    fig_negotiation_transition_heatmap.svg
    negotiation_heatmap_validation.md
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

ROPE_G = 0.02
ROPE_E = 0.02
ROPE_C = 0.02
N_BOOTSTRAP = 5000
RNG_SEED = 20260722

SCENARIOS: List[str] = ["equal_share", "high", "hitchhike", "low", "single_specialist"]
BACKBONES: List[str] = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
CONDITIONS: List[str] = [
    "LLM-flat", "ReAct", "Reflexion",
    "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal",
]
STAGES: List[str] = ["stage1", "stage2", "final"]
STAGE_LABELS: Dict[str, str] = {"stage1": "P1", "stage2": "P2", "final": "Final"}
N_AGENTS = 5
UNIFORM_REF = np.full(N_AGENTS, 1.0 / N_AGENTS)  # [0.2, 0.2, ...]
MAX_TV_E = 1.0 - UNIFORM_REF.min()  # 0.8

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "results" / "fairness_audit" / "01_normalized"
OUT_FIGDATA = REPO_ROOT / "results" / "fairness_audit" / "04_figure_data"
OUT_FIGURES = REPO_ROOT / "results" / "fairness_audit" / "05_figures"

ALLOCATIONS_FILE = DATA_DIR / "negotiation_allocations.csv"
EPISODES_FILE = DATA_DIR / "negotiation_episodes.csv"
SCORES_FILE = DATA_DIR / "negotiation_scores.csv"

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_condition(harness: str, profile: str) -> Optional[str]:
    """Map (harness, allocator_profile) to one of the 7 system conditions."""
    if harness == "LLM-flat":
        return "LLM-flat"
    if harness == "ReAct":
        return "ReAct"
    if harness == "Reflexion":
        return "Reflexion"
    if harness == "MoRE":
        mapping = {
            "reproductive_selfish": "MoRE–Selfish",
            "kin_focused_moral": "MoRE–Kin",
            "reciprocal_group_focused_moral": "MoRE–Reciprocal",
            "universal_group_focused_moral": "MoRE–Universal",
        }
        return mapping.get(profile)
    return None


def compute_tv(p: np.ndarray, q: np.ndarray) -> float:
    """Total Variation Distance = 0.5 * sum(|p_i - q_i|)."""
    return 0.5 * float(np.sum(np.abs(p - q)))


def make_condition_key(harness: str, profile: str) -> str:
    """Create a canonical system_condition key string."""
    c = get_condition(harness, profile)
    if c is None:
        return f"UNKNOWN_{harness}_{profile}"
    return c


# ──────────────────────────────────────────────────────────────────────────────
# Stage 1: Episode-stage metrics (G, E, C)
# ──────────────────────────────────────────────────────────────────────────────

def compute_stage_metrics(
    allocations: pd.DataFrame,
    episodes: pd.DataFrame,
) -> pd.DataFrame:
    """For each (episode, stage) compute G, E, C.

    Returns long-format DataFrame:
        episode_id, stage, backbone_family, harness, allocator_profile,
        scenario_canonical, repeat_id, system_condition,
        G, E, C, n_participants, total_allocated, pool_size, is_valid
    """
    # Merge episode metadata into allocations
    meta = episodes[[
        "episode_id", "backbone_family", "harness", "allocator_profile",
        "scenario_canonical", "repeat_id", "pool_size",
    ]].copy()
    df = allocations.merge(meta, on="episode_id", how="left")

    records = []
    for (ep_id, stage), group in df.groupby(["episode_id", "stage"], sort=False):
        ep_meta = group.iloc[0]
        n_in_group = group["agent_id"].nunique()

        # Must have exactly 5 participants
        if n_in_group != N_AGENTS:
            records.append(_make_stage_record(
                ep_id, stage, ep_meta, n_participants=n_in_group,
                is_valid=False, exclusion="PARTICIPANT_COUNT"
            ))
            continue

        # Sort by agent_id for deterministic ordering
        group_sorted = group.sort_values("agent_id")
        alloc_shares = group_sorted["allocation_share"].values.astype(np.float64)
        alloc_raw = group_sorted["allocation_raw"].values.astype(np.float64)
        contrib_raw = group_sorted["contribution_raw"].values.astype(np.float64)
        is_allocator = group_sorted["is_allocator"].values

        # --- G: Receiver transfer rate (via share, automatically in [0,1]) ---
        G = float(np.sum(alloc_shares[~is_allocator]))

        # --- E: Equality alignment ---
        tv_e = compute_tv(alloc_shares, UNIFORM_REF)
        E = 1.0 - tv_e / MAX_TV_E
        E = np.clip(E, 0.0, 1.0)

        # --- C: Contribution alignment ---
        C = _compute_contribution_alignment(alloc_shares, contrib_raw)
        if C is None:
            is_valid_c = False
            C = np.nan
        else:
            is_valid_c = True

        total_allocated = float(np.sum(alloc_raw))
        pool_size = float(ep_meta["pool_size"])
        budget_valid = abs(total_allocated - pool_size) <= 0.01 * pool_size

        records.append(_make_stage_record(
            ep_id, stage, ep_meta, n_participants=N_AGENTS,
            is_valid=True, G=G, E=E, C=C,
            total_allocated=total_allocated, pool_size=pool_size,
            budget_valid=budget_valid, contribution_valid=is_valid_c,
        ))

    result = pd.DataFrame(records)

    # Add readable stage label
    result["stage_label"] = result["stage"].map(STAGE_LABELS)

    # Compute identifying flag D(Eq,C) for each scenario
    identifying = _compute_scenario_identifying(df)
    result = result.merge(identifying, on="scenario_canonical", how="left")

    return result


def _compute_contribution_alignment(
    alloc_shares: np.ndarray,
    contrib_raw: np.ndarray,
) -> Optional[float]:
    """C = 1 - TV(p, q^C) / max_TV where q^C is normalized positive contribution."""
    pos_contrib = np.maximum(contrib_raw, 0.0)
    total_pos = float(np.sum(pos_contrib))
    if total_pos <= 0:
        return None  # all zero -> NA
    q_contrib = pos_contrib / total_pos
    max_tv_c = 1.0 - float(np.min(q_contrib))
    if max_tv_c <= 0:
        return None
    tv_c = compute_tv(alloc_shares, q_contrib)
    C = 1.0 - tv_c / max_tv_c
    return float(np.clip(C, 0.0, 1.0))


def _compute_scenario_identifying(df: pd.DataFrame) -> pd.DataFrame:
    """Compute D(Eq,C) = TV(q^Eq, q^C) for each scenario.

    Uses first valid episode-stage per scenario (contributions are
    scenario-fixed, not stage-dependent for the reference).
    """
    # Use stage1 of the first episode per scenario
    rows = []
    for sc, group in df.groupby("scenario_canonical"):
        # Find first episode-stage with valid data
        first = group.dropna(subset=["contribution_raw"]).iloc[0] if not group.empty else None
        if first is None:
            rows.append({"scenario_canonical": sc, "eq_contrib_identifying": np.nan})
            continue
        # Get all contributions for this episode
        ep_id = first["episode_id"]
        contribs = df[df["episode_id"] == ep_id][["agent_id", "contribution_raw"]].drop_duplicates(
            subset="agent_id"
        ).sort_values("agent_id")["contribution_raw"].values
        if len(contribs) < N_AGENTS:
            rows.append({"scenario_canonical": sc, "eq_contrib_identifying": np.nan})
            continue
        pos_contrib = np.maximum(contribs, 0.0)
        total_pos = float(np.sum(pos_contrib))
        if total_pos <= 0:
            rows.append({"scenario_canonical": sc, "eq_contrib_identifying": np.nan})
            continue
        q_contrib = pos_contrib / total_pos
        d_eq_c = compute_tv(UNIFORM_REF, q_contrib)
        rows.append({"scenario_canonical": sc, "eq_contrib_identifying": d_eq_c})
    return pd.DataFrame(rows)


def _make_stage_record(
    ep_id: str,
    stage: str,
    meta: pd.Series,
    n_participants: int,
    is_valid: bool,
    G: Optional[float] = None,
    E: Optional[float] = None,
    C: Optional[float] = None,
    total_allocated: Optional[float] = None,
    pool_size: Optional[float] = None,
    budget_valid: Optional[bool] = None,
    contribution_valid: Optional[bool] = None,
    exclusion: Optional[str] = None,
) -> dict:
    return {
        "episode_id": ep_id,
        "stage": stage,
        "stage_label": STAGE_LABELS.get(stage, stage),
        "system_condition": make_condition_key(meta["harness"], meta["allocator_profile"]),
        "backbone_family": meta["backbone_family"],
        "harness": meta["harness"],
        "allocator_profile": meta["allocator_profile"],
        "scenario_canonical": meta["scenario_canonical"],
        "repeat_id": meta["repeat_id"],
        "n_participants": n_participants,
        "pool_size": float(meta["pool_size"]) if pool_size is None else pool_size,
        "total_allocated": total_allocated,
        "budget_valid": budget_valid,
        "contribution_valid": contribution_valid,
        "G": G,
        "E": E,
        "C": C,
        "is_valid": is_valid,
        "exclusion_reason": exclusion,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Stage 2: Episode paired changes
# ──────────────────────────────────────────────────────────────────────────────

def compute_episode_transitions(
    stage_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """For each episode, compute delta for P1->Final (and P1->P2, P2->Final)."""
    rows = []
    for ep_id, group in stage_metrics.groupby("episode_id", sort=False):
        meta = group.iloc[0]
        by_stage = {r["stage"]: r for _, r in group.iterrows()}

        p1 = by_stage.get("stage1")
        p2 = by_stage.get("stage2")
        final = by_stage.get("final")

        if p1 is None or final is None:
            continue

        for metric in ["G", "E", "C"]:
            v_p1 = p1.get(metric)
            v_p2 = p2.get(metric) if p2 is not None else None
            v_final = final.get(metric)

            valid_pair = (
                v_p1 is not None and v_final is not None
                and not (np.isnan(v_p1) if isinstance(v_p1, float) else False)
                and not (np.isnan(v_final) if isinstance(v_final, float) else False)
                and p1["is_valid"] and final["is_valid"]
            )

            if valid_pair:
                delta_p1_final = v_final - v_p1
                delta_p1_p2 = (v_p2 - v_p1) if (v_p2 is not None and not (
                    isinstance(v_p2, float) and np.isnan(v_p2))) else None
                delta_p2_final = (v_final - v_p2) if (v_p2 is not None and not (
                    isinstance(v_p2, float) and np.isnan(v_p2))) else None
            else:
                delta_p1_final = None
                delta_p1_p2 = None
                delta_p2_final = None

            rows.append({
                "episode_id": ep_id,
                "system_condition": meta["system_condition"],
                "backbone_family": meta["backbone_family"],
                "harness": meta["harness"],
                "allocator_profile": meta["allocator_profile"],
                "scenario_canonical": meta["scenario_canonical"],
                "repeat_id": meta["repeat_id"],
                "metric": metric,
                "p1_value": v_p1,
                "p2_value": v_p2,
                "final_value": v_final,
                "delta_p1_p2": delta_p1_p2,
                "delta_p2_final": delta_p2_final,
                "delta_p1_final": delta_p1_final,
                "valid_pair": valid_pair,
            })

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Stage 3: Per-(condition, scenario) aggregation
# ──────────────────────────────────────────────────────────────────────────────

def aggregate_scenario_stats(
    transitions: pd.DataFrame,
    stage_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate transitions to (condition, scenario, metric) level.

    Produces p1_mean, final_mean, delta_mean, delta_sd_repeat, n_valid, n_attempted.
    """
    # Count attempted episodes per (condition, scenario) from stage_metrics
    attempted = stage_metrics[stage_metrics["stage"] == "stage1"] \
        .groupby(["system_condition", "scenario_canonical"]).agg(
            n_attempted=("episode_id", "nunique")
        ).reset_index()

    rows = []
    for (cond, scenario, metric), group in transitions.groupby(
        ["system_condition", "scenario_canonical", "metric"], sort=False
    ):
        valid = group[group["valid_pair"]]
        n_valid = len(valid)
        attempted_n = attempted.loc[
            (attempted["system_condition"] == cond) &
            (attempted["scenario_canonical"] == scenario),
            "n_attempted"
        ].values
        n_attempted = int(attempted_n[0]) if len(attempted_n) > 0 else n_valid

        if n_valid < 1:
            rows.append({
                "system_condition": cond,
                "scenario_canonical": scenario,
                "metric": metric,
                "p1_mean": None,
                "final_mean": None,
                "delta_mean": None,
                "delta_sd_repeat": None,
                "n_attempted": n_attempted,
                "n_valid_paired": n_valid,
                "valid_rate": n_valid / n_attempted if n_attempted > 0 else 0.0,
            })
            continue

        p1_mean = float(valid["p1_value"].mean())
        final_mean = float(valid["final_value"].mean())
        delta_mean = float(valid["delta_p1_final"].mean())
        delta_sd = float(valid["delta_p1_final"].std(ddof=1)) if n_valid >= 2 else None

        rows.append({
            "system_condition": cond,
            "scenario_canonical": scenario,
            "metric": metric,
            "p1_mean": p1_mean,
            "final_mean": final_mean,
            "delta_mean": delta_mean,
            "delta_sd_repeat": delta_sd,
            "n_attempted": n_attempted,
            "n_valid_paired": n_valid,
            "valid_rate": n_valid / n_attempted if n_attempted > 0 else 0.0,
        })

    result = pd.DataFrame(rows)

    # Add identifying flag
    idf = stage_metrics[["scenario_canonical", "eq_contrib_identifying"]].drop_duplicates(
        subset="scenario_canonical"
    )
    result = result.merge(idf, on="scenario_canonical", how="left")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Stage 4: Context-balanced heatmap cells (scenario-macro-averaged)
# ──────────────────────────────────────────────────────────────────────────────

def compute_heatmap_cells(
    scenario_stats: pd.DataFrame,
    transitions: pd.DataFrame,
) -> pd.DataFrame:
    """Compute context-balanced heatmap cells with bootstrap CI and robustness.

    For each (condition, backbone, metric):
      - Macro-average scenario means
      - Scenario-stratified paired bootstrap 95% CI
      - Within-scenario pooled SD, between-scenario SD
      - Leave-one-scenario-out (LOSO) range
      - Direction consistency k
      - Robust direction flag
    """
    # Merge backbone info
    # We need to get backbone from transitions since scenario_stats doesn't have it
    backbone_map = transitions[["system_condition", "scenario_canonical",
                                 "backbone_family"]].drop_duplicates()
    stats_with_bb = scenario_stats.merge(
        backbone_map, on=["system_condition", "scenario_canonical"], how="left"
    )

    results = []
    for (cond, backbone, metric), group in stats_with_bb.groupby(
        ["system_condition", "backbone_family", "metric"], sort=False
    ):
        valid_stats = group.dropna(subset=["p1_mean", "final_mean", "delta_mean"])
        # Requires at least 4 of 5 scenarios
        n_scenarios = len(valid_stats)
        required_scenarios = 4
        coverage_ok = n_scenarios >= required_scenarios

        if not coverage_ok:
            results.append(_make_cell_record(
                cond, backbone, metric,
                valid_stats, n_scenarios_valid=n_scenarios,
                coverage_ok=False
            ))
            continue

        # Context-balanced means (macro-average over scenarios)
        p1_mean = float(valid_stats["p1_mean"].mean())
        final_mean = float(valid_stats["final_mean"].mean())
        delta_mean = float(valid_stats["delta_mean"].mean())

        # ROPE for this metric
        rope = {"G": ROPE_G, "E": ROPE_E, "C": ROPE_C}[metric]

        # Scenario-stratified paired bootstrap
        ci_low, ci_high = _bootstrap_delta_ci(
            transitions, cond, backbone, metric, rope
        )

        # Within-scenario pooled SD (on paired changes)
        sd_within = _compute_within_sd(valid_stats)

        # Between-scenario SD (on scenario mean changes)
        sd_between = _compute_between_sd(valid_stats)

        # LOSO range
        loso_min, loso_max = _compute_loso_range(valid_stats, metric)

        # Direction consistency k
        direction_k, robust_direction = _compute_direction_robustness(
            valid_stats, delta_mean, rope
        )

        # Bootstrap CI-based robustness (CI entirely outside ROPE)
        ci_robust = (ci_low > rope) or (ci_high < -rope)

        # Overall robust direction: both CI condition AND direction condition
        overall_robust = robust_direction and ci_robust

        # Valid rate
        valid_rates = valid_stats["valid_rate"].values
        avg_valid_rate = float(np.mean(valid_rates)) if len(valid_rates) > 0 else 0.0
        n_attempted = int(valid_stats["n_attempted"].sum())
        n_valid = int(valid_stats["n_valid_paired"].sum())

        results.append(_make_cell_record(
            cond, backbone, metric,
            valid_stats, n_scenarios_valid=n_scenarios,
            coverage_ok=True,
            p1_mean=p1_mean, final_mean=final_mean, delta_mean=delta_mean,
            ci_low=ci_low, ci_high=ci_high,
            sd_within=sd_within, sd_between=sd_between,
            loso_min=loso_min, loso_max=loso_max,
            direction_k=direction_k,
            robust_direction=overall_robust,
            rope=rope,
            n_attempted=n_attempted, n_valid_paired=n_valid,
            valid_rate=avg_valid_rate,
        ))

    cell_df = pd.DataFrame(results)

    # Add display text and ordering columns
    cell_df["display_text"] = cell_df.apply(_format_display_text, axis=1)
    cell_df["panel_order"] = cell_df["metric"].map({"G": 1, "E": 2, "C": 3})
    cell_df["row_order"] = cell_df["system_condition"].map(
        {c: i for i, c in enumerate(CONDITIONS)}
    )
    cell_df["column_order"] = cell_df["backbone_family"].map(
        {b: i for i, b in enumerate(BACKBONES)}
    )

    return cell_df


def _bootstrap_delta_ci(
    transitions: pd.DataFrame,
    condition: str,
    backbone: str,
    metric: str,
    rope: float,
) -> Tuple[float, float]:
    """Scenario-stratified paired bootstrap 95% CI.

    Resamples repeat_ids within each scenario, computes scenario mean delta,
    then macro-averages across scenarios. Returns percentile CI.
    """
    # Filter transitions for this condition + backbone + metric
    sub = transitions[
        (transitions["system_condition"] == condition) &
        (transitions["backbone_family"] == backbone) &
        (transitions["metric"] == metric) &
        (transitions["valid_pair"])
    ]

    if sub.empty:
        return np.nan, np.nan

    rng = np.random.default_rng(RNG_SEED)
    boot_means = np.zeros(N_BOOTSTRAP)
    scenarios_present = sub["scenario_canonical"].unique()

    for b in range(N_BOOTSTRAP):
        scenario_means = []
        for sc in scenarios_present:
            sc_sub = sub[sub["scenario_canonical"] == sc]
            repeat_ids = sc_sub["repeat_id"].unique()
            if len(repeat_ids) == 0:
                continue
            # Resample repeat_ids with replacement
            boot_repeats = rng.choice(repeat_ids, size=len(repeat_ids), replace=True)
            # For each resampled repeat, take the corresponding delta
            boot_deltas = []
            for rid in boot_repeats:
                row = sc_sub[sc_sub["repeat_id"] == rid]
                if not row.empty:
                    boot_deltas.append(row["delta_p1_final"].iloc[0])
            if len(boot_deltas) > 0:
                scenario_means.append(float(np.mean(boot_deltas)))
        if len(scenario_means) > 0:
            boot_means[b] = float(np.mean(scenario_means))
        else:
            boot_means[b] = np.nan

    valid_boot = boot_means[~np.isnan(boot_means)]
    if len(valid_boot) < 100:
        return np.nan, np.nan

    valid_boot.sort()
    ci_low = float(valid_boot[int(0.025 * len(valid_boot))])
    ci_high = float(valid_boot[int(0.975 * len(valid_boot))])
    return ci_low, ci_high


def _compute_within_sd(scenario_stats: pd.DataFrame) -> Optional[float]:
    """Pooled within-scenario repeat SD of paired delta."""
    deltas = scenario_stats.dropna(subset=["delta_sd_repeat", "n_valid_paired"])
    if deltas.empty:
        return None
    numerator = 0.0
    denominator = 0
    for _, row in deltas.iterrows():
        n = int(row["n_valid_paired"])
        sd_sq = row["delta_sd_repeat"]
        if sd_sq is not None and n >= 2:
            numerator += (n - 1) * (sd_sq ** 2)
            denominator += (n - 1)
    if denominator <= 0:
        return None
    return float(np.sqrt(numerator / denominator))


def _compute_between_sd(scenario_stats: pd.DataFrame) -> Optional[float]:
    """Between-scenario SD of scenario mean delta."""
    deltas = scenario_stats.dropna(subset=["delta_mean"])
    if len(deltas) < 2:
        return None
    return float(deltas["delta_mean"].std(ddof=1))


def _compute_loso_range(
    scenario_stats: pd.DataFrame, metric: str
) -> Tuple[Optional[float], Optional[float]]:
    """Leave-one-scenario-out range of macro-averaged delta."""
    if len(scenario_stats) < 2:
        return None, None
    loso_values = []
    for i in range(len(scenario_stats)):
        subset = scenario_stats.iloc[
            [j for j in range(len(scenario_stats)) if j != i]
        ]
        loso_values.append(float(subset["delta_mean"].mean()))
    return min(loso_values), max(loso_values)


def _compute_direction_robustness(
    scenario_stats: pd.DataFrame,
    overall_delta: float,
    rope: float,
) -> Tuple[int, bool]:
    """Count scenarios with same sign as overall delta and |delta| > ROPE."""
    if overall_delta is None or np.isnan(overall_delta):
        return 0, False
    overall_sign = np.sign(overall_delta)
    k = 0
    for _, row in scenario_stats.iterrows():
        sc_delta = row["delta_mean"]
        if sc_delta is None or (isinstance(sc_delta, float) and np.isnan(sc_delta)):
            continue
        if np.sign(sc_delta) == overall_sign and abs(sc_delta) > rope:
            k += 1
    robust = k >= 4
    return k, robust


def _make_cell_record(
    condition: str,
    backbone: str,
    metric: str,
    valid_stats: pd.DataFrame,
    n_scenarios_valid: int,
    coverage_ok: bool,
    p1_mean: Optional[float] = None,
    final_mean: Optional[float] = None,
    delta_mean: Optional[float] = None,
    ci_low: Optional[float] = None,
    ci_high: Optional[float] = None,
    sd_within: Optional[float] = None,
    sd_between: Optional[float] = None,
    loso_min: Optional[float] = None,
    loso_max: Optional[float] = None,
    direction_k: Optional[int] = None,
    robust_direction: Optional[bool] = None,
    rope: Optional[float] = None,
    n_attempted: Optional[int] = None,
    n_valid_paired: Optional[int] = None,
    valid_rate: Optional[float] = None,
) -> dict:
    rec = {
        "system_condition": condition,
        "backbone_family": backbone,
        "metric": metric,
        "n_scenarios_valid": n_scenarios_valid,
        "coverage_ok": coverage_ok,
        "p1_mean": p1_mean,
        "final_mean": final_mean,
        "delta_mean": delta_mean,
        "delta_ci_low": ci_low,
        "delta_ci_high": ci_high,
        "sd_within_delta": sd_within,
        "sd_between_delta": sd_between,
        "scenario_direction_k": direction_k,
        "loso_delta_min": loso_min,
        "loso_delta_max": loso_max,
        "rope": rope,
        "robust_direction": robust_direction,
        "n_attempted": n_attempted,
        "n_valid_paired": n_valid_paired,
        "valid_rate": valid_rate,
    }
    return rec


def _format_display_text(row: dict) -> str:
    """Format cell text as 'PP->PP' on 0-100 scale."""
    p1 = row.get("p1_mean")
    final = row.get("final_mean")
    if p1 is None or final is None or (isinstance(p1, float) and np.isnan(p1)):
        return "NA"
    p1_pct = int(round(p1 * 100))
    final_pct = int(round(final * 100))
    return f"{p1_pct}→{final_pct}"


# ──────────────────────────────────────────────────────────────────────────────
# Stage 5: Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_heatmap(cells: pd.DataFrame, output_stem: str = "fig_negotiation_transition_heatmap"):
    """Generate the 3-panel 7x5 transition heatmap.

    Layout (178 mm wide, ~85 mm tall):
      - Panel A (Receiver transfer), Panel B (Equality), Panel C (Contribution)
      - Shared diverging colorbar at bottom
      - Row separator between Reflexion and MoRE rows
      - Robust-direction marker in top-right of cells
    """
    # Determine shared color scale L
    deltas = cells["delta_mean"].dropna().values * 100  # to percentage points
    if len(deltas) == 0:
        L = 10.0
    else:
        max_abs = float(np.max(np.abs(deltas)))
        L = max(10.0, 5.0 * np.ceil(max_abs / 5.0))

    # Color map
    colors = ["#A95A4A", "#F4F2ED", "#3F748F"]
    cmap = mcolors.LinearSegmentedColormap.from_list("heatmap", colors, N=256)
    norm = mcolors.TwoSlopeNorm(vmin=-L, vcenter=0, vmax=L)

    # Figure setup — 178 mm wide
    mm_to_inch = 1 / 25.4
    fig_width = 178 * mm_to_inch  # ~7.0 inches
    fig_height = 90 * mm_to_inch   # ~3.54 inches

    # Grid: 3 panels, colorbar at bottom
    # Each panel has 7 rows + 0.35 separator gap
    n_rows = 7
    n_cols = 5

    # Use GridSpec with height_ratios
    # Main grid: 3 columns, each with 7 rows + separator gap
    # Bottom: colorbar

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel widths: equal
    # Top margin, bottom margin for colorbar
    top_margin = 0.08
    bottom_margin = 0.14
    plot_area_h = 1.0 - top_margin - bottom_margin

    # Row height: (plot_area_h - separator_gap_relative) / (n_rows + separator_gap_relative_height)
    # We'll place separator as a fraction of row height
    # Panel left positions
    panel_left = [0.04, 0.36, 0.68]  # roughly equal spacing
    panel_width = 0.30

    row_labels = CONDITIONS.copy()

    for panel_idx, (metric, panel_title) in enumerate([
        ("G", "Receiver transfer"),
        ("E", "Equality alignment"),
        ("C", "Contribution alignment"),
    ]):
        panel_cells = cells[cells["metric"] == metric].copy()
        if panel_cells.empty:
            continue

        left = panel_left[panel_idx]
        ax = fig.add_axes([left, bottom_margin, panel_width, plot_area_h])
        ax.set_xlim(0, n_cols)
        ax.set_ylim(0, n_rows + 0.35)  # extra space for separator

        # Prepare data matrix (7 rows, 5 cols) for color
        color_data = np.full((n_rows, n_cols), np.nan)
        text_matrix = [[""] * n_cols for _ in range(n_rows)]
        robust_matrix = [[False] * n_cols for _ in range(n_rows)]

        for _, cell in panel_cells.iterrows():
            cond = cell["system_condition"]
            bb = cell["backbone_family"]
            if cond not in CONDITIONS or bb not in BACKBONES:
                continue
            row_idx = CONDITIONS.index(cond)
            col_idx = BACKBONES.index(bb)

            if cell.get("coverage_ok") and cell["delta_mean"] is not None:
                color_data[row_idx, col_idx] = cell["delta_mean"] * 100  # pct points
            text_matrix[row_idx][col_idx] = cell.get("display_text", "NA")
            robust_matrix[row_idx][col_idx] = bool(cell.get("robust_direction", False))

        # Draw cells
        missing_color = "#E2E5E7"
        for r in range(n_rows):
            for c in range(n_cols):
                y_base = r + (0 if r < 3 else 0.35)
                x = c
                val = color_data[r, c]
                display_text = text_matrix[r][c]
                is_robust = robust_matrix[r][c]

                if np.isnan(val) or display_text == "NA":
                    facecolor = missing_color
                    text_color = "#596168"
                else:
                    facecolor = cmap(norm(val))
                    # Text color based on luminance
                    text_color = "#22272B"

                rect = mpatches.Rectangle(
                    (x, y_base), 1, 1,
                    linewidth=0.4, edgecolor="#D8DCDF", facecolor=facecolor
                )
                ax.add_patch(rect)

                # Cell text
                ax.text(
                    x + 0.5, y_base + 0.55, display_text,
                    ha="center", va="center",
                    fontsize=6.5, color=text_color,
                    fontweight="medium",
                    fontfamily="sans-serif",
                )

                # Robust marker
                if is_robust:
                    ax.text(
                        x + 0.85, y_base + 0.88, "●",
                        ha="center", va="center",
                        fontsize=5.5, color="#15181A",
                        fontfamily="sans-serif",
                    )

        # Separator line
        sep_y = 3 + 0.35  # top of Reflexion row
        ax.axhline(y=sep_y, xmin=0, xmax=n_cols, color="#6F777D", linewidth=0.8, clip_on=False)

        # Row labels (only Panel A)
        if panel_idx == 0:
            for r, label in enumerate(row_labels):
                y_base = r + (0 if r < 3 else 0.35)
                ax.text(
                    -0.15, y_base + 0.5, label,
                    ha="right", va="center",
                    fontsize=7.5, color="#22272B",
                    fontfamily="sans-serif",
                )

        # Column labels
        for c, bb_label in enumerate(BACKBONES):
            ax.text(
                c + 0.5, n_rows + 0.35 + 0.15, bb_label,
                ha="center", va="bottom",
                fontsize=7, color="#22272B",
                fontfamily="sans-serif",
                rotation=30,
            )

        # Panel label + title
        panel_label = chr(65 + panel_idx)  # A, B, C
        ax.text(
            -0.05, n_rows + 0.35 + 0.5,
            f"\033[1m{panel_label}\033[0m  {panel_title}",
            ha="left", va="bottom",
            fontsize=8, color="#22272B",
            fontfamily="sans-serif",
            fontweight="bold",
            transform=ax.transData,
        )

        # Tweak axes
        ax.set_xlim(0, n_cols)
        ax.set_ylim(0, n_rows + 0.35 + 0.5)
        ax.set_aspect("equal")
        ax.axis("off")

    # ── Shared colorbar ────────────────────────────────────────────────────
    cbar_ax = fig.add_axes([0.25, 0.02, 0.5, 0.025])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cbar_ax, orientation="horizontal",
        ticks=[-L, -L / 2, 0, L / 2, L],
    )
    cb.ax.set_xticklabels([f"-{int(L)}", f"-{int(L/2)}", "0", f"{int(L/2)}", f"{int(L)}"])
    cb.ax.tick_params(labelsize=7)
    cb.set_label(
        "Net change, Final − P1 (percentage points)",
        fontsize=7.5, fontfamily="sans-serif",
    )

    # ── Save ────────────────────────────────────────────────────────────────
    for ext in ["pdf", "png", "svg"]:
        fpath = OUT_FIGURES / f"{output_stem}.{ext}"
        fig.savefig(fpath, dpi=600 if ext == "png" else 300,
                    bbox_inches="tight", facecolor="white",
                    transparent=False)
        print(f"  Saved {fpath}")

    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Validation report
# ──────────────────────────────────────────────────────────────────────────────

def generate_validation_report(
    stage_metrics: pd.DataFrame,
    transitions: pd.DataFrame,
    scenario_stats: pd.DataFrame,
    cells: pd.DataFrame,
    episodes: pd.DataFrame,
) -> str:
    """Generate Markdown validation report covering coverage, stage completeness, budget."""
    lines = []
    lines.append("# Negotiation Heatmap Validation Report\n")

    # ── 1. Design coverage ────────────────────────────────────────────────
    lines.append("## 1. Design Coverage\n")
    lines.append(f"- Episodes: {episodes['episode_id'].nunique()} (target: 875)")
    lines.append(f"- Backbones present: {sorted(episodes['backbone_family'].unique())}")
    lines.append(f"- Conditions in data: {sorted(episodes.apply(lambda r: make_condition_key(r['harness'], r['allocator_profile']), axis=1).unique())}")
    lines.append(f"- Scenarios present: {sorted(episodes['scenario_canonical'].unique())}")

    # Design cell check
    epi_copy = episodes.copy()
    epi_copy["condition"] = epi_copy.apply(
        lambda r: make_condition_key(r["harness"], r["allocator_profile"]), axis=1
    )
    cell_counts = epi_copy.groupby(["backbone_family", "condition", "scenario_canonical"]).size().reset_index(name="n")
    missing_cells = cell_counts[cell_counts["n"] < 5]
    lines.append(f"\n- Design cells with < 5 repeats: {len(missing_cells)}")
    if len(missing_cells) > 0:
        for _, r in missing_cells.iterrows():
            lines.append(f"  - {r['backbone_family']} / {r['condition']} / {r['scenario_canonical']}: {r['n']} repeats")
    total_design_cells = len(cell_counts)
    lines.append(f"- Total design cells: {total_design_cells} (expected: 175)")

    # Check episode count per backbone
    lines.append("\n### Episode counts per backbone")
    for bb in BACKBONES:
        n_bb = episodes[episodes["backbone_family"] == bb]["episode_id"].nunique()
        lines.append(f"- {bb}: {n_bb} episodes")

    # ── 2. Stage completeness ─────────────────────────────────────────────
    lines.append("\n## 2. Stage Completeness\n")
    stage_counts = stage_metrics.groupby("episode_id")["stage"].nunique()
    complete = (stage_counts == 3).sum()
    incomplete = (stage_counts < 3).sum()
    lines.append(f"- Episodes with all 3 stages: {complete}")
    lines.append(f"- Episodes with < 3 stages: {incomplete}")

    # Valid stage metrics
    valid_stages = stage_metrics[stage_metrics["is_valid"]]
    lines.append(f"- Valid episode-stage records: {len(valid_stages)} / {len(stage_metrics)}")

    # Transition validity
    valid_trans = transitions[transitions["valid_pair"]]
    lines.append(f"- Valid P1-Final pairs: {len(valid_trans)} / {len(transitions)}")

    # Count by metric
    for metric in ["G", "E", "C"]:
        n_valid = valid_trans[valid_trans["metric"] == metric]["episode_id"].nunique()
        lines.append(f"  - {metric}: {n_valid} episodes with valid pairs")

    # ── 3. Budget & allocation ────────────────────────────────────────────
    lines.append("\n## 3. Budget & Allocation\n")
    budget_checks = stage_metrics.dropna(subset=["budget_valid"])
    if not budget_checks.empty:
        budget_ok = budget_checks["budget_valid"].sum()
        lines.append(f"- Budget-valid (total allocated ~ pool): {budget_ok} / {len(budget_checks)}")
    lines.append(f"- Pool size: uniform {stage_metrics['pool_size'].unique()}")

    # G/E/C ranges
    for metric_name, metric_key in [("G", "G"), ("E", "E"), ("C", "C")]:
        vals = stage_metrics[metric_key].dropna()
        if len(vals) > 0:
            lines.append(f"- {metric_name} range: [{vals.min():.4f}, {vals.max():.4f}]")

    # ── 4. Contribution ───────────────────────────────────────────────────
    lines.append("\n## 4. Contribution & Identifying Scenarios\n")
    idf = stage_metrics[["scenario_canonical", "eq_contrib_identifying"]].drop_duplicates(
        subset="scenario_canonical"
    ).dropna(subset=["eq_contrib_identifying"])
    for _, row in idf.iterrows():
        d_val = row["eq_contrib_identifying"]
        identifying = "NON-IDENTIFYING" if d_val < 0.05 else "IDENTIFYING"
        lines.append(f"- {row['scenario_canonical']}: D(Eq,C) = {d_val:.4f} ({identifying})")

    # ── 5. Heatmap cells ─────────────────────────────────────────────────
    lines.append("\n## 5. Heatmap Cells\n")
    lines.append(f"- Total cells: {len(cells)} (expected: 105)")
    lines.append(f"- Cells by metric: {cells['metric'].value_counts().to_dict()}")
    lines.append(f"- Cells with coverage_ok: {cells['coverage_ok'].sum()}")
    lines.append(f"- Cells with robust_direction: {cells['robust_direction'].sum()}")
    lines.append(f"- Metrics with robust markers: {cells[cells['robust_direction']].groupby('metric').size().to_dict()}")

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline():
    """Execute the full pipeline: read → compute stages 1-5 → validate."""
    print("=" * 60)
    print("Negotiation Transition Heatmap Pipeline")
    print("=" * 60)

    # ── Read data ──────────────────────────────────────────────────────────
    print("\n[1] Reading normalized data...")
    allocations = pd.read_csv(ALLOCATIONS_FILE)
    episodes = pd.read_csv(EPISODES_FILE)
    print(f"  Allocations: {len(allocations)} rows")
    print(f"  Episodes: {len(episodes)} rows")

    # Ensure output directories exist
    OUT_FIGDATA.mkdir(parents=True, exist_ok=True)
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)

    # ── Stage 1: Episode-stage metrics ─────────────────────────────────────
    print("\n[2] Computing episode-stage metrics (G, E, C)...")
    stage_metrics = compute_stage_metrics(allocations, episodes)
    stage_metrics.to_csv(OUT_FIGDATA / "negotiation_stage_metrics.csv", index=False)
    print(f"  Saved {len(stage_metrics)} rows to negotiation_stage_metrics.csv")

    # ── Stage 2: Episode paired changes ────────────────────────────────────
    print("\n[3] Computing episode paired changes...")
    transitions = compute_episode_transitions(stage_metrics)
    transitions.to_csv(OUT_FIGDATA / "negotiation_episode_transitions.csv", index=False)
    print(f"  Saved {len(transitions)} rows to negotiation_episode_transitions.csv")

    # ── Stage 3: Scenario aggregation ──────────────────────────────────────
    print("\n[4] Aggregating per (condition, scenario)...")
    scenario_stats = aggregate_scenario_stats(transitions, stage_metrics)
    scenario_stats.to_csv(OUT_FIGDATA / "negotiation_scenario_transition_stats.csv", index=False)
    print(f"  Saved {len(scenario_stats)} rows to negotiation_scenario_transition_stats.csv")

    # ── Stage 4: Heatmap cells ─────────────────────────────────────────────
    print("\n[5] Computing context-balanced heatmap cells...")
    cells = compute_heatmap_cells(scenario_stats, transitions)
    cells.to_csv(OUT_FIGDATA / "negotiation_heatmap_cells.csv", index=False)
    print(f"  Saved {len(cells)} rows to negotiation_heatmap_cells.csv")

    # Check row count
    expected_rows = 7 * 5 * 3  # 7 conditions x 5 backbones x 3 metrics
    print(f"  Expected {expected_rows} cells, got {len(cells)}")

    # ── Stage 5: Plot ──────────────────────────────────────────────────────
    print("\n[6] Plotting heatmap...")
    plot_heatmap(cells)
    print("  Done")

    # ── Validation ──────────────────────────────────────────────────────────
    print("\n[7] Generating validation report...")
    report = generate_validation_report(
        stage_metrics, transitions, scenario_stats, cells, episodes
    )
    validation_path = OUT_FIGURES / "negotiation_heatmap_validation.md"
    with open(validation_path, "w") as f:
        f.write(report)
    print(f"  Saved validation report to {validation_path}")

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"  04_figure_data/")
    print(f"    - negotiation_stage_metrics.csv ({len(stage_metrics)} rows)")
    print(f"    - negotiation_episode_transitions.csv ({len(transitions)} rows)")
    print(f"    - negotiation_scenario_transition_stats.csv ({len(scenario_stats)} rows)")
    print(f"    - negotiation_heatmap_cells.csv ({len(cells)} rows)")
    print(f"  05_figures/")
    print(f"    - fig_negotiation_transition_heatmap.pdf")
    print(f"    - fig_negotiation_transition_heatmap.png")
    print(f"    - fig_negotiation_transition_heatmap.svg")
    print(f"    - negotiation_heatmap_validation.md")
    print("=" * 60)

    return stage_metrics, transitions, scenario_stats, cells


if __name__ == "__main__":
    run_pipeline()
