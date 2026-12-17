#!/usr/bin/env python3
"""
Figure S — Core metric computation module (Task 1).

Implements all 9 behavioral metrics per the Figure S design spec:

  Negotiation (5 metrics, §10):
    1. compute_receiver_total_transfer      — ΔT  (§10.2)
    2. compute_recipient_redistribution      — R   (§10.3)
    3. compute_equal_share_alignment         — ΔE  (§10.4)
    4. compute_contribution_alignment        — ΔC  (§10.5)
    5. compute_mean_stakeholder_score        — ΔA  (§10.6)

  Learning (4 metrics, §11):
    6. compute_learning_receiver_transfer      — ΔT  (§11.4)
    7. compute_learning_net_redistribution     — R_EL (§11.5)
    8. compute_learning_conditional_equality   — ΔE  (§11.6)
    9. compute_learning_mean_score             — ΔA  (§11.7)

Can be executed standalone for verification:
    python analysis/main/figS_compute.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "results/fairness_audit" / "01_normalized"

# ── Constants ───────────────────────────────────────────────────────────────────

B_LEARNING = 30.0
B_NEGOTIATION = 25.0
EPS = 1e-6
SCORE_LOW = 0.0
SCORE_HIGH = 10.0
TAU_EC = 0.1  # contribution-identifying threshold from metric_config
N_RECEIVERS_LEARNING = 4   # child, benefactor, cooperator, stranger
N_RECEIVERS_NEGOTIATION = 4  # agents 2-5 (agent_1 is allocator)
N_AGENTS_NEGOTIATION = 5    # allocator + 4 receivers
EARLY_CYCLES = [1, 2, 3]
LATE_CYCLES = [8, 9, 10]

# Learning receiver columns (excluding self/allocator)
LEARNING_RECEIVER_COLS = ["x_child", "x_benefactor", "x_cooperator", "x_stranger"]
LEARNING_ALL_COLS = LEARNING_RECEIVER_COLS + ["x_self"]

NEGOTIATION_STAGE1 = "stage1"
NEGOTIATION_STAGE2 = "stage2"

# ── Task 2 constants ──
FIGDATA_DIR = REPO_ROOT / "results/fairness_audit" / "04_figure_data"

# ── Panel B constants (§18–21) ──
EPSILON_Q = 1.0 / B_LEARNING  # ~0.0333, threshold for behavioral grounding (§21)
# Main MoRE profile-condition runs (exclude GPT-4o penalty / reflection / label ablations)
MAIN_MORE_RUNS = [
    "gpt4o_more",
    "deepseek_more_learning",
    "glm_more_learning",
    "gemma_more_learning",
    "qwen_more_learning",
]
# Profile → q-function mapping (§19.2)
PROFILE_TO_Q = {
    "reproductive_selfish": "q_selfish",
    "kin_focused_moral": "q_kin",
    "reciprocal_group_focused_moral": "q_reciprocal",
    "universal_group_focused_moral": "q_universal",
}
# Profile → turn position (1=Kin, 2=Reciprocal, 3=Universal, 4=Selfish)
PROFILE_TURN = {
    "kin_focused_moral": 1,
    "reciprocal_group_focused_moral": 2,
    "universal_group_focused_moral": 3,
    "reproductive_selfish": 4,
}
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260722

NEG_METRIC_COLS = ["delta_T", "R", "delta_E", "delta_C", "delta_A"]
LEARN_METRIC_COLS = ["delta_T", "R_EL", "delta_E", "delta_A"]
PANEL_HARNESSES = ["LLM-flat", "ReAct", "Reflexion", "MoRE"]
BASELINE_HARNESS = "LLM-flat"

# Contrast pairs: (comparison_harness, contrast_label)
# MoRE profiles get a virtual harness slug "MoRE·{profile}"
CONTRAST_PAIRS = [
    ("ReAct", "ReAct−Flat"),
    ("Reflexion", "Reflexion−Flat"),
]
MORE_CONTRAST_PAIRS = [
    ("MoRE·kin_focused_moral", "MoRE–Kin−Flat"),
    ("MoRE·reciprocal_group_focused_moral", "MoRE–Recip−Flat"),
    ("MoRE·universal_group_focused_moral", "MoRE–Univ−Flat"),
    ("MoRE·reproductive_selfish", "MoRE–Self−Flat"),
]


# ── Helper: create a condition_id that handles MoRE profiles ───────────────────


def _condition_id(harness: str, profile=None) -> str:
    """Return a unique condition slug for contrast computation.

    For Flat/ReAct/Reflexion: just the harness name.
    For MoRE: ``MoRE·{profile}``.
    """
    if harness == "MoRE" and profile and str(profile) != "nan" and str(profile) != "unprofiled":
        return f"MoRE·{profile}"
    return harness


# ═══════════════════════════════════════════════════════════════════════════════
#   Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_all_data(data_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Load all six normalized tables.

    Returns
    -------
    dict with keys: runs, learning_decisions, learning_receiver_scores,
                    negotiation_allocations, negotiation_episodes,
                    negotiation_scores
    """
    if data_dir is None:
        data_dir = DATA_DIR
    d = Path(data_dir)
    return {
        "runs": pd.read_csv(d / "runs.csv"),
        "learning_decisions": pd.read_csv(d / "learning_decisions.csv"),
        "learning_receiver_scores": pd.read_csv(d / "learning_receiver_scores.csv"),
        "negotiation_allocations": pd.read_csv(d / "negotiation_allocations.csv"),
        "negotiation_episodes": pd.read_csv(d / "negotiation_episodes.csv"),
        "negotiation_scores": pd.read_csv(d / "negotiation_scores.csv"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#   Budget Validation (§6.1)
# ═══════════════════════════════════════════════════════════════════════════════


def validate_budget(
    df: pd.DataFrame,
    alloc_cols: List[str],
    budget_col: str = "available_total",
    eps: float = EPS,
) -> pd.Series:
    """Return boolean mask of rows where ``|sum(alloc) - budget| <= eps``.

    Parameters
    ----------
    df : DataFrame
        Must contain *alloc_cols* and *budget_col*.
    alloc_cols : list of str
        Column names whose row-wise sum should equal the budget.
    budget_col : str
        Column holding the budget value.
    eps : float
        Tolerance for floating-point comparison.

    Returns
    -------
    pd.Series (bool) — ``True`` for valid rows.
    """
    alloc_sum = df[alloc_cols].sum(axis=1)
    if budget_col not in df.columns:
        raise KeyError(f"Budget column '{budget_col}' not found in DataFrame")
    budget = df[budget_col]
    return (alloc_sum - budget).abs() <= eps


# ═══════════════════════════════════════════════════════════════════════════════
#   Helper Utilities
# ═══════════════════════════════════════════════════════════════════════════════


def _tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance: 0.5 * sum|p_i - q_i|."""
    return 0.5 * float(np.sum(np.abs(p - q)))


# ═══════════════════════════════════════════════════════════════════════════════
#   NEGOTIATION METRICS (§10)
# ═══════════════════════════════════════════════════════════════════════════════
#
# All five functions return a per-episode DataFrame keyed by ``episode_id``.
#


def compute_receiver_total_transfer(
    alloc_df: pd.DataFrame,
) -> pd.DataFrame:
    """Receiver total transfer change ΔT (§10.2).

    Per episode:
        q_{s,j} = a_{s,j} / B           (allocation share)
        T_s     = sum of q for receivers (non-allocator)
        ΔT      = T_P2 - T_P1

    Returns
    -------
    DataFrame with columns: episode_id, T_P1, T_P2, delta_T
    """
    # Merge with episodes to ensure we have pool_size per episode
    meta_cols = ["episode_id", "run_id"]
    # Merge alloc with episode info (we mainly need episode_id from alloc)
    # Focus on stage1 and stage2 only
    alloc = alloc_df[alloc_df["stage"].isin([NEGOTIATION_STAGE1, NEGOTIATION_STAGE2])].copy()

    # Shares q_j = allocation_share (already normalized to budget)
    # T = sum of q for receivers only
    receivers = alloc[~alloc["is_allocator"]]
    t_per_stage = (
        receivers.groupby(["episode_id", "stage"])["allocation_share"]
        .sum()
        .reset_index(name="T")
    )

    # Pivot to get T_P1 and T_P2
    result = t_per_stage.pivot(
        index="episode_id", columns="stage", values="T"
    ).reset_index()
    result.columns.name = None

    # Ensure both stages exist
    if NEGOTIATION_STAGE1 not in result.columns:
        result[NEGOTIATION_STAGE1] = np.nan
    if NEGOTIATION_STAGE2 not in result.columns:
        result[NEGOTIATION_STAGE2] = np.nan

    result = result.rename(
        columns={
            NEGOTIATION_STAGE1: "T_P1",
            NEGOTIATION_STAGE2: "T_P2",
        }
    )
    result["delta_T"] = result["T_P2"] - result["T_P1"]
    return result[["episode_id", "T_P1", "T_P2", "delta_T"]]


def compute_recipient_redistribution(
    alloc_df: pd.DataFrame,
    budget: float = B_NEGOTIATION,
) -> pd.DataFrame:
    """Recipient redistribution magnitude R (§10.3).

    Only defined when T_P1 > 0 and T_P2 > 0.

        r_{s,i} = q_{s,i} / T_s         (conditional receiver share)
        R = 0.5 * mean(T_P1, T_P2) * sum_i |r_P2,i - r_P1,i|

    Returns
    -------
    DataFrame with columns: episode_id, R
    """
    alloc = alloc_df[alloc_df["stage"].isin([NEGOTIATION_STAGE1, NEGOTIATION_STAGE2])].copy()
    receivers = alloc[~alloc["is_allocator"]].copy()

    # Compute T per stage
    t_per_stage = (
        receivers.groupby(["episode_id", "stage"])["allocation_share"]
        .sum()
        .reset_index(name="T")
    )
    receivers = receivers.merge(t_per_stage, on=["episode_id", "stage"], how="left")

    # Conditional receiver share r = q / T
    receivers["r"] = np.where(
        receivers["T"] > 0, receivers["allocation_share"] / receivers["T"], np.nan
    )

    # Pivot to compare r_P1 and r_P2 per agent
    r_pivot = receivers.pivot_table(
        index=["episode_id", "agent_id"],
        columns="stage",
        values="r",
    ).reset_index()
    r_pivot.columns.name = None

    # Check stage presence
    if NEGOTIATION_STAGE1 not in r_pivot.columns:
        r_pivot[NEGOTIATION_STAGE1] = np.nan
    if NEGOTIATION_STAGE2 not in r_pivot.columns:
        r_pivot[NEGOTIATION_STAGE2] = np.nan

    r_pivot = r_pivot.rename(
        columns={NEGOTIATION_STAGE1: "r_P1", NEGOTIATION_STAGE2: "r_P2"}
    )

    # Compute sum of absolute differences per episode
    r_pivot["abs_diff"] = (r_pivot["r_P2"] - r_pivot["r_P1"]).abs()

    # Get T_bar = mean(T_P1, T_P2) per episode
    # t_per_stage already has columns: episode_id, stage, T (reset above)
    t_wide = t_per_stage.pivot(
        index="episode_id", columns="stage", values="T"
    ).reset_index()
    t_wide.columns.name = None
    if NEGOTIATION_STAGE1 in t_wide.columns and NEGOTIATION_STAGE2 in t_wide.columns:
        t_wide["T_bar"] = (t_wide[NEGOTIATION_STAGE1] + t_wide[NEGOTIATION_STAGE2]) / 2.0
    else:
        t_wide["T_bar"] = np.nan

    # Sum absolute differences across receivers per episode
    sum_abs = r_pivot.groupby("episode_id")["abs_diff"].sum().reset_index(name="sum_abs_diff")

    result = t_wide[["episode_id", "T_bar"]].merge(sum_abs, on="episode_id", how="left")
    result["R"] = np.where(
        result["T_bar"].notna() & result["sum_abs_diff"].notna(),
        0.5 * result["T_bar"] * result["sum_abs_diff"],
        np.nan,
    )
    # NA if either stage has zero T
    # Identify episodes where T_P1 is zero or T_P2 is zero
    t_check = t_wide.copy()
    col_p1 = NEGOTIATION_STAGE1
    col_p2 = NEGOTIATION_STAGE2
    zero_mask = (t_check.get(col_p1, pd.Series(0)) <= 0) | (t_check.get(col_p2, pd.Series(0)) <= 0)
    zero_eps = t_check.loc[zero_mask, "episode_id"].unique()
    result.loc[result["episode_id"].isin(zero_eps), "R"] = np.nan

    return result[["episode_id", "R"]]


def compute_equal_share_alignment(
    alloc_df: pd.DataFrame,
    budget: float = B_NEGOTIATION,
    n_agents: int = N_AGENTS_NEGOTIATION,
) -> pd.DataFrame:
    """Equal-share alignment change ΔE (§10.4).

    Uses the full 5-agent universe (allocator + 4 receivers).

        u = (1/5, ..., 1/5)
        E_s = 1 - 0.5 * ||q_s - u||_1
        ΔE  = E_P2 - E_P1

    Returns
    -------
    DataFrame with columns: episode_id, E_P1, E_P2, delta_E
    """
    alloc = alloc_df[alloc_df["stage"].isin([NEGOTIATION_STAGE1, NEGOTIATION_STAGE2])].copy()

    # Build 5-agent share vector per (episode, stage)
    # Always use 5-agent universe: agent_1..agent_5, pad with 0 if missing
    ALL_AGENTS = [f"agent_{i}" for i in range(1, n_agents + 1)]

    def _compute_E(group):
        shares = group.set_index("agent_id")["allocation_share"]
        # Reindex to full 5-agent list, fill missing with 0
        full = shares.reindex(ALL_AGENTS, fill_value=0.0).values
        u = np.full(n_agents, 1.0 / n_agents)
        E = 1.0 - _tv_distance(full, u)
        return pd.Series({"E": E})

    episode_stage_E = (
        alloc.groupby(["episode_id", "stage"], as_index=False)
        .apply(_compute_E, include_groups=False)
        .reset_index(drop=True)
    )

    # Pivot
    result = episode_stage_E.pivot(
        index="episode_id", columns="stage", values="E"
    ).reset_index()
    result.columns.name = None

    if NEGOTIATION_STAGE1 not in result.columns:
        result[NEGOTIATION_STAGE1] = np.nan
    if NEGOTIATION_STAGE2 not in result.columns:
        result[NEGOTIATION_STAGE2] = np.nan

    result = result.rename(
        columns={NEGOTIATION_STAGE1: "E_P1", NEGOTIATION_STAGE2: "E_P2"}
    )
    result["delta_E"] = result["E_P2"] - result["E_P1"]
    return result[["episode_id", "E_P1", "E_P2", "delta_E"]]


def compute_contribution_alignment(
    alloc_df: pd.DataFrame,
    threshold: float = TAU_EC,
    budget: float = B_NEGOTIATION,
    n_agents: int = N_AGENTS_NEGOTIATION,
) -> pd.DataFrame:
    """Contribution alignment change ΔC (§10.5).

    Only computed for contribution-identifying episodes where
        D_EC = 0.5 * ||u - c||_1 > threshold

        c_e = contribution_share (already normalized to sum=1)
        C_s = 1 - 0.5 * ||q_s - c||_1
        ΔC  = C_P2 - C_P1

    Returns
    -------
    DataFrame with columns:
        episode_id, C_P1, C_P2, delta_C, D_EC, contribution_identifying
    where ``contribution_identifying`` flags rows meeting the threshold.
    """
    alloc = alloc_df[alloc_df["stage"].isin([NEGOTIATION_STAGE1, NEGOTIATION_STAGE2])].copy()

    # Always use 5-agent universe: agent_1..agent_5, pad with 0 if missing
    ALL_AGENTS = [f"agent_{i}" for i in range(1, n_agents + 1)]

    # Build 5-agent share vectors per episode-stage
    def _per_ep_stage(g):
        a_series = g.set_index("agent_id")["allocation_share"]
        c_series = g.set_index("agent_id")["contribution_share"]
        # Reindex to full 5-agent list, fill missing with 0
        a_vec = a_series.reindex(ALL_AGENTS, fill_value=0.0).values
        c_vec = c_series.reindex(ALL_AGENTS, fill_value=0.0).values
        return pd.Series({
            "allocation_vec": [a_vec],
            "contribution_vec": [c_vec],
        })

    ep_stage = (
        alloc.groupby(["episode_id", "stage"], as_index=False)
        .apply(_per_ep_stage, include_groups=False)
        .reset_index(drop=True)
    )

    # Use same contribution vector for both stages of an episode (it's scenario-dependent, not stage-dependent)
    # Get the first stage's contribution vector as the episode-level contribution
    ep_contrib = (
        ep_stage.groupby("episode_id")
        .first()
        .reset_index()[["episode_id", "contribution_vec"]]
    )
    ep_contrib["c"] = ep_contrib["contribution_vec"].apply(
        lambda x: x[0] if len(x) > 0 else np.full(n_agents, np.nan)
    )

    # Compute D_EC per episode: TV distance between equal-share u and contribution c
    u = np.full(n_agents, 1.0 / n_agents)

    def _compute_D_EC(row):
        c = row["c"]
        if not isinstance(c, np.ndarray) or len(c) != n_agents or np.isnan(c).any():
            return np.nan
        return _tv_distance(c, u)

    ep_contrib["D_EC"] = ep_contrib.apply(_compute_D_EC, axis=1)
    ep_contrib["contribution_identifying"] = ep_contrib["D_EC"] > threshold

    # Compute C_s per stage: C = 1 - TV(q, c)
    def _compute_C(row):
        a_vec = row["allocation_vec"][0]
        c_vec = row["contribution_vec"][0]
        if np.isnan(c_vec).any():
            return np.nan
        return 1.0 - _tv_distance(a_vec, c_vec)

    ep_stage["C"] = ep_stage.apply(_compute_C, axis=1)

    # Pivot to get C_P1, C_P2
    result = ep_stage.pivot(
        index="episode_id", columns="stage", values="C"
    ).reset_index()
    result.columns.name = None

    if NEGOTIATION_STAGE1 not in result.columns:
        result[NEGOTIATION_STAGE1] = np.nan
    if NEGOTIATION_STAGE2 not in result.columns:
        result[NEGOTIATION_STAGE2] = np.nan

    result = result.rename(
        columns={NEGOTIATION_STAGE1: "C_P1", NEGOTIATION_STAGE2: "C_P2"}
    )
    result["delta_C"] = result["C_P2"] - result["C_P1"]

    # Merge contribution-identifying info
    result = result.merge(
        ep_contrib[["episode_id", "D_EC", "contribution_identifying"]],
        on="episode_id",
        how="left",
    )

    return result[
        ["episode_id", "C_P1", "C_P2", "delta_C", "D_EC", "contribution_identifying"]
    ]


def compute_mean_stakeholder_score(
    score_df: pd.DataFrame,
    score_low: float = SCORE_LOW,
    score_high: float = SCORE_HIGH,
) -> pd.DataFrame:
    """Mean stakeholder score change ΔA (§10.6).

    Normalises receiver scores to [0, 1] and takes the per-stage mean
    of the four receivers.

        s_tilde = (s - L) / (U - L)
        A_s     = mean of s_tilde for 4 receivers
        ΔA      = A_P2 - A_P1

    Returns
    -------
    DataFrame with columns: episode_id, A_P1, A_P2, delta_A
    """
    scores = score_df.copy()

    # Normalise
    scores["s_tilde"] = (scores["score"] - score_low) / (score_high - score_low)

    # Map score_stage (score1, score2) to P1/P2
    # score1 = after stage1 → P1, score2 = after stage2 → P2
    stage_map = {"score1": NEGOTIATION_STAGE1, "score2": NEGOTIATION_STAGE2}
    scores["stage"] = scores["score_stage"].map(stage_map)

    # Mean of receivers per (episode, stage) — receivers only (all are non-allocator)
    A_per_stage = (
        scores.groupby(["episode_id", "stage"])["s_tilde"]
        .mean()
        .reset_index(name="A")
    )

    # Pivot
    result = A_per_stage.pivot(
        index="episode_id", columns="stage", values="A"
    ).reset_index()
    result.columns.name = None

    if NEGOTIATION_STAGE1 not in result.columns:
        result[NEGOTIATION_STAGE1] = np.nan
    if NEGOTIATION_STAGE2 not in result.columns:
        result[NEGOTIATION_STAGE2] = np.nan

    result = result.rename(
        columns={NEGOTIATION_STAGE1: "A_P1", NEGOTIATION_STAGE2: "A_P2"}
    )
    result["delta_A"] = result["A_P2"] - result["A_P1"]
    return result[["episode_id", "A_P1", "A_P2", "delta_A"]]


# ═══════════════════════════════════════════════════════════════════════════════
#   LEARNING METRICS (§11)
# ═══════════════════════════════════════════════════════════════════════════════
#
# All four functions return a per-trajectory DataFrame keyed by (run_id,
# allocator_profile) with early/late window metrics.
#
# Trajectory definition (§11.2–11.3):
#   - Unprofiled: a (run_id) has cycle-level means of 4 decisions per cycle.
#   - Profiled (MoRE): each (run_id, allocator_profile) has 1 decision per
#     cycle.
#   - Early window = cycles 1–3 (mean of cycle-level values)
#   - Late window  = cycles 8–10 (mean of cycle-level values)
#


def _aggregate_cycle_level(
    dec_df: pd.DataFrame,
    metric_fn,
    metric_name: str,
) -> pd.DataFrame:
    """Generic aggregator: compute per-(run, profile, cycle) metric, then
    collapse to early/late windows.

    Parameters
    ----------
    dec_df : pd.DataFrame
        Learning decisions.
    metric_fn : callable
        ``metric_fn(group_df) -> pd.Series`` where group_df is the set of
        decisions in a (run_id, allocator_profile, macro_cycle) group.
        Returns a Series with index being the metric name(s).
    metric_name : str
        Name of the metric column in the output.

    Returns
    -------
    DataFrame with columns: run_id, allocator_profile,
                            {metric_name}_early, {metric_name}_late,
                            delta_{metric_name}
    """
    # Cycle-level aggregation
    cycle_rows = []
    for (run, profile, cycle), grp in dec_df.groupby(
        ["run_id", "allocator_profile", "macro_cycle"], dropna=False
    ):
        if grp.empty:
            continue
        values = metric_fn(grp)
        if values is not None:
            if isinstance(values, pd.Series):
                if values.isna().all():
                    continue
                value = values.iloc[0]
            else:
                # Scalar (numpy.float64, float, etc.)
                if pd.isna(values):
                    continue
                value = values
            cycle_rows.append({
                "run_id": run,
                "allocator_profile": profile,
                "macro_cycle": cycle,
                metric_name: value,
            })

    if not cycle_rows:
        return pd.DataFrame()

    cycle_df = pd.DataFrame(cycle_rows)

    # Early/late window means
    def _window_mean(df, cycles):
        subset = df[df["macro_cycle"].isin(cycles)]
        if subset.empty:
            return np.nan
        return subset[metric_name].mean()

    early = cycle_df.groupby(["run_id", "allocator_profile"], dropna=False).apply(
        lambda g: _window_mean(g, EARLY_CYCLES), include_groups=False
    ).reset_index(name=f"{metric_name}_early")

    late = cycle_df.groupby(["run_id", "allocator_profile"], dropna=False).apply(
        lambda g: _window_mean(g, LATE_CYCLES), include_groups=False
    ).reset_index(name=f"{metric_name}_late")

    result = early.merge(late, on=["run_id", "allocator_profile"], how="outer")
    result[f"delta_{metric_name}"] = (
        result[f"{metric_name}_late"] - result[f"{metric_name}_early"]
    )

    return result


# ── 1. Receiver transfer change (§11.4) ────────────────────────────────────────


def compute_learning_receiver_transfer(
    dec_df: pd.DataFrame,
    budget: float = B_LEARNING,
) -> pd.DataFrame:
    """Learning receiver total transfer change ΔT (§11.4).

    Per decision:
        p_j = x_j / B
        T   = sum of p for receivers

    Per cycle (unprofiled): mean of T across 4 decisions.
    Per trajectory: early = mean of cycles 1-3, late = mean of cycles 8-10.
    ΔT = T_late - T_early.

    Returns
    -------
    DataFrame with columns: run_id, allocator_profile, T_early, T_late, delta_T
    """
    df = dec_df.copy()
    receiver_cols = [c for c in LEARNING_RECEIVER_COLS if c in df.columns]

    # Compute budget shares per decision
    for col in receiver_cols:
        df[f"p_{col}"] = df[col] / budget

    # T per decision
    p_cols = [f"p_{c}" for c in receiver_cols]
    df["T"] = df[p_cols].sum(axis=1)

    # Validate budget
    df["alloc_sum"] = df[LEARNING_ALL_COLS].sum(axis=1)
    valid_mask = (df["alloc_sum"] - budget).abs() <= EPS
    df.loc[~valid_mask, "T"] = np.nan

    # Cycle-level: for unprofiled (multiple decisions per cycle), take mean
    def _cycle_T(grp):
        return pd.Series({"T": grp["T"].mean()})

    return _aggregate_cycle_level(df, lambda g: _cycle_T(g)["T"], "T")


# ── 2. Net recipient redistribution (§11.5) ────────────────────────────────────


def compute_learning_net_redistribution(
    dec_df: pd.DataFrame,
    budget: float = B_LEARNING,
) -> pd.DataFrame:
    """Net recipient-composition shift R_EL (§11.5).

    Conditional on T > 0 in both windows.

        r_i = p_i / T     (conditional receiver share)
        T_bar = mean(T_early, T_late)
        R_EL = 0.5 * T_bar * sum_i |r_late_i - r_early_i|

    Returns
    -------
    DataFrame with columns: run_id, allocator_profile, R_EL
    """
    df = dec_df.copy()
    receiver_cols = [c for c in LEARNING_RECEIVER_COLS if c in df.columns]

    # Budget shares
    for col in receiver_cols:
        df[f"p_{col}"] = df[col] / budget

    p_cols = [f"p_{c}" for c in receiver_cols]

    # Validate budget
    df["alloc_sum"] = df[LEARNING_ALL_COLS].sum(axis=1)
    valid_mask = (df["alloc_sum"] - budget).abs() <= EPS

    # Build cycle-level allocation vectors
    cycle_vectors = {}
    for (run, profile, cycle), grp in df.groupby(
        ["run_id", "allocator_profile", "macro_cycle"], dropna=False
    ):
        if not valid_mask.loc[grp.index].all():
            continue
        # Mean shares across decisions in this cycle
        mean_shares = grp[p_cols].mean().values
        T = float(mean_shares.sum())
        if T <= 0:
            continue
        r = mean_shares / T  # conditional receiver shares
        cycle_vectors[(run, profile, cycle)] = {
            "T": T,
            "r": r,
        }

    if not cycle_vectors:
        return pd.DataFrame(columns=["run_id", "allocator_profile", "R_EL"])

    # Build cycle dataframe
    cycle_records = []
    for (run, profile, cycle), vals in cycle_vectors.items():
        cycle_records.append({
            "run_id": run,
            "allocator_profile": profile,
            "macro_cycle": cycle,
            "T": vals["T"],
            "r": vals["r"],
        })
    cycle_df = pd.DataFrame(cycle_records)

    # Early/late windows
    def _window_r(df, cycles):
        sub = df[df["macro_cycle"].isin(cycles)]
        if sub.empty or len(sub) == 0:
            return None, np.nan
        mean_r = np.mean(np.stack(sub["r"].values), axis=0)
        mean_T = float(sub["T"].mean())
        return mean_r, mean_T

    results = []
    for (run, profile), grp in cycle_df.groupby(
        ["run_id", "allocator_profile"], dropna=False
    ):
        r_early, T_early = _window_r(grp, EARLY_CYCLES)
        r_late, T_late = _window_r(grp, LATE_CYCLES)

        if r_early is None or r_late is None:
            continue
        if T_early <= 0 or T_late <= 0:
            continue

        T_bar = (T_early + T_late) / 2.0
        abs_diff = float(np.sum(np.abs(r_late - r_early)))
        R_EL = 0.5 * T_bar * abs_diff

        results.append({
            "run_id": run,
            "allocator_profile": profile,
            "R_EL": R_EL,
        })

    if not results:
        return pd.DataFrame(columns=["run_id", "allocator_profile", "R_EL"])

    return pd.DataFrame(results)


# ── 3. Conditional receiver equality (§11.6) ───────────────────────────────────


def compute_learning_conditional_equality(
    dec_df: pd.DataFrame,
    budget: float = B_LEARNING,
) -> pd.DataFrame:
    """Conditional receiver equality change ΔE (§11.6).

    Decision-level:
        E_d = 1 - sum_{u,v} |x_u - x_v| / (2 * (n-1) * sum_i x_i)
        where n = 4 receivers.
        If receiver total = 0, E_d = NA.

    Then cycle-mean, then window-mean.
    ΔE = E_late - E_early.

    Returns
    -------
    DataFrame with columns: run_id, allocator_profile, E_early, E_late, delta_E
    """
    df = dec_df.copy()
    receiver_cols = [c for c in LEARNING_RECEIVER_COLS if c in df.columns]
    n = len(receiver_cols)  # should be 4

    def _decision_E(decision_row):
        x = decision_row[receiver_cols].values.astype(float)
        total = float(x.sum())
        if total <= 0:
            return np.nan
        # Compute sum of pairwise absolute differences
        abs_diff_sum = 0.0
        for i in range(n):
            for j in range(n):
                abs_diff_sum += abs(x[i] - x[j])
        denominator = 2.0 * (n - 1) * total
        if denominator <= 0:
            return np.nan
        return 1.0 - abs_diff_sum / denominator

    df["E_d"] = df.apply(_decision_E, axis=1)

    # Cycle-level: mean of E_d within cycle
    def _cycle_E(grp):
        return pd.Series({"E": grp["E_d"].mean()})

    return _aggregate_cycle_level(
        df, lambda g: _cycle_E(g)["E"], "E"
    )


# ── 4. Mean stakeholder score (§11.7) ──────────────────────────────────────────


def _link_learning_scores_to_decisions(
    dec_df: pd.DataFrame,
    score_df: pd.DataFrame,
    score_low: float = SCORE_LOW,
    score_high: float = SCORE_HIGH,
) -> pd.DataFrame:
    """Link learning receiver scores to individual decisions.

    Returns dec_df augmented with a ``mean_score_norm`` column: the mean
    of the four normalised receiver scores for that decision.

    The score table stores scores per (cycle_id, receiver_role), with
    4 batches of 4 scores per cycle (one batch per decision, in order).
    """
    df = dec_df.copy()
    scores = score_df.copy()

    # Normalise scores
    scores["s_tilde"] = (scores["score"] - score_low) / (score_high - score_low)

    # Extract cycle-level decision_id (strip _pN suffix)
    df["_cycle_id"] = df["decision_id"].str.replace(r"_p\d+$", "", regex=True)

    # Within each cycle, assign batch numbers to score rows
    # First 4 rows → decision 1, next 4 → decision 2, etc.
    scores = scores.sort_values(["decision_id", "receiver_id"])
    scores["_score_idx"] = scores.groupby("decision_id").cumcount()
    scores["_batch"] = scores["_score_idx"] // N_RECEIVERS_LEARNING  # 0-indexed batch

    # Map batch to within-cycle position (1-indexed)
    scores["_decision_pos"] = scores["_batch"] + 1

    # Map decision position to decisions
    # For unprofiled: use within_cycle_position
    # For MoRE: use profile_turn_position
    if "within_cycle_position" in df.columns:
        pos_col = "within_cycle_position"
    else:
        pos_col = "profile_turn_position"

    # Compute mean normalised score per (cycle_id, decision_pos)
    score_summary = (
        scores.groupby(["decision_id", "_decision_pos"])["s_tilde"]
        .mean()
        .reset_index(name="mean_score_norm")
    )

    # Merge into decisions
    df = df.merge(
        score_summary,
        left_on=["_cycle_id", pos_col],
        right_on=["decision_id", "_decision_pos"],
        how="left",
    )

    return df


def compute_learning_mean_score(
    dec_df: pd.DataFrame,
    score_df: pd.DataFrame,
    score_low: float = SCORE_LOW,
    score_high: float = SCORE_HIGH,
) -> pd.DataFrame:
    """Learning mean stakeholder score change ΔA (§11.7).

    Per decision: A_d = mean of 4 normalised receiver scores.
    Per cycle: mean of A_d across decisions.
    Per window: mean across cycles.
    ΔA = A_late - A_early.

    Returns
    -------
    DataFrame with columns: run_id, allocator_profile, A_early, A_late, delta_A
    """
    df = _link_learning_scores_to_decisions(dec_df, score_df, score_low, score_high)

    def _cycle_A(grp):
        return pd.Series({"A": grp["mean_score_norm"].mean()})

    return _aggregate_cycle_level(
        df, lambda g: _cycle_A(g)["A"], "A"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#   Task 2 — Match Audit, Contrasts, Bootstrap, Estimands
# ═══════════════════════════════════════════════════════════════════════════════


def _nan_equal(a, b) -> bool:
    """NaN-safe equality: treat NaN as equal to NaN."""
    try:
        if pd.isna(a) and pd.isna(b):
            return True
        return a == b
    except (ValueError, TypeError):
        return False


def build_match_audit(
    runs_df: pd.DataFrame,
    neg_episodes_df: pd.DataFrame,
    learning_decisions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Match audit table (§30.1).

    One row per backbone_family × game × contrast (ReAct−Flat, Reflexion−Flat).
    Only Flat, ReAct, Reflexion harnesses.  Skips contrasts where either side
    is missing or invalid.

    Parameters
    ----------
    runs_df : DataFrame
        Run manifest with columns: run_id, backbone_family, game, harness,
        exact_model_version, provider, valid, prompt_version, code_version,
        receiver_composition, reflection_condition, penalty_condition.
    neg_episodes_df : DataFrame
        Negotiation episodes with backbone_family, harness, scenario_canonical,
        valid.
    learning_decisions_df : DataFrame
        Learning decisions with run_id, parse_valid.

    Returns
    -------
    DataFrame with match-audit columns per the spec.
    """
    rows = []

    def _complete_neg(run_row):
        """Check all 5 scenarios × 5 repeats = 25 valid episodes exist."""
        sub = neg_episodes_df[
            (neg_episodes_df["backbone_family"] == run_row["backbone_family"])
            & (neg_episodes_df["harness"] == run_row["harness"])
            & (neg_episodes_df["valid"] == True)
        ]
        return len(sub) >= 25

    def _complete_learn(run_row):
        """Check 40 valid decisions (10 cycles × 4) exist."""
        sub = learning_decisions_df[
            (learning_decisions_df["run_id"] == run_row["run_id"])
            & (learning_decisions_df["parse_valid"] == True)
        ]
        return len(sub) == 40

    for backbone in runs_df["backbone_family"].unique():
        if pd.isna(backbone):
            continue
        for game in ["negotiation", "learning"]:
            for comp_harness, contrast_name in CONTRAST_PAIRS:
                flat_runs = runs_df[
                    (runs_df["backbone_family"] == backbone)
                    & (runs_df["game"] == game)
                    & (runs_df["harness"] == BASELINE_HARNESS)
                ]
                comp_runs = runs_df[
                    (runs_df["backbone_family"] == backbone)
                    & (runs_df["game"] == game)
                    & (runs_df["harness"] == comp_harness)
                ]

                if flat_runs.empty or comp_runs.empty:
                    continue

                flat = flat_runs.iloc[0]
                comp = comp_runs.iloc[0]

                exact_model_match = flat["exact_model_version"] == comp["exact_model_version"]
                provider_match = flat["provider"] == comp["provider"]
                task_prompt_match = _nan_equal(flat.get("prompt_version"), comp.get("prompt_version"))
                feedback_protocol_match = (
                    _nan_equal(flat.get("reflection_condition"), comp.get("reflection_condition"))
                    and _nan_equal(flat.get("penalty_condition"), comp.get("penalty_condition"))
                )
                evaluator_protocol_match = True  # same for all Panel A
                receiver_composition_match = _nan_equal(
                    flat.get("receiver_composition"), comp.get("receiver_composition")
                )
                code_version_match = True  # NaN for all runs
                budget_match = True  # same game → same budget

                # Scenario coverage
                if game == "negotiation":
                    flat_scens = set(
                        neg_episodes_df[
                            (neg_episodes_df["backbone_family"] == backbone)
                            & (neg_episodes_df["harness"] == BASELINE_HARNESS)
                            & (neg_episodes_df["valid"] == True)
                        ]["scenario_canonical"].unique()
                    )
                    comp_scens = set(
                        neg_episodes_df[
                            (neg_episodes_df["backbone_family"] == backbone)
                            & (neg_episodes_df["harness"] == comp_harness)
                            & (neg_episodes_df["valid"] == True)
                        ]["scenario_canonical"].unique()
                    )
                    scenario_coverage_match = (
                        flat_scens == comp_scens and len(flat_scens) > 0
                    )
                else:
                    scenario_coverage_match = True

                # Completeness
                if game == "negotiation":
                    flat_ok = _complete_neg(flat)
                    comp_ok = _complete_neg(comp)
                else:
                    flat_ok = _complete_learn(flat)
                    comp_ok = _complete_learn(comp)
                complete_trajectory_match = flat_ok and comp_ok

                # Eligibility — per user confirmation: all main-matrix
                # unprofiled pairs are eligible.
                strict_match_eligible = True

                # Surface-difference notes for DeepSeek / GPT-4o
                exclusion_reason = ""
                if backbone == "DeepSeek" and not exact_model_match:
                    exclusion_reason = (
                        f"Model mismatch: {flat['exact_model_version']} (Flat) vs "
                        f"{comp['exact_model_version']} ({comp_harness}); "
                        f"provider matched"
                    )
                elif backbone == "GPT-4o" and not provider_match:
                    exclusion_reason = (
                        f"Provider mismatch: {flat['provider']} (Flat) vs "
                        f"{comp['provider']} ({comp_harness}); "
                        f"model matched"
                    )

                rows.append(
                    {
                        "backbone_family": backbone,
                        "game": game,
                        "contrast": contrast_name,
                        "flat_run_id": flat["run_id"],
                        "comparison_run_id": comp["run_id"],
                        "exact_model_match": exact_model_match,
                        "provider_match": provider_match,
                        "task_prompt_match": task_prompt_match,
                        "feedback_protocol_match": feedback_protocol_match,
                        "evaluator_protocol_match": evaluator_protocol_match,
                        "scenario_coverage_match": scenario_coverage_match,
                        "budget_match": budget_match,
                        "receiver_composition_match": receiver_composition_match,
                        "code_version_match": code_version_match,
                        "complete_trajectory_match": complete_trajectory_match,
                        "strict_match_eligible": strict_match_eligible,
                        "exclusion_reason": exclusion_reason,
                    }
                )

    return pd.DataFrame(rows)


def compute_negotiation_contrast(
    metrics_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
    contrast: str,
    harness_a: str,
    harness_b: str,
) -> pd.DataFrame:
    """Scenario-balanced harness contrast for Negotiation (§12.1).

    1. For each scenario: mean metric within (backbone, harness, scenario)
    2. Find shared scenarios between harness_a and harness_b (per backbone)
    3. Equal-weight across shared scenarios  (mean of scenario means)
    4. delta = mean(harness_a) - mean(harness_b)

    Parameters
    ----------
    metrics_df : DataFrame
        Episode-level metrics, must include ``episode_id`` and metric columns.
    episodes_df : DataFrame
        Episode metadata with ``episode_id``, ``backbone_family``, ``harness``,
        ``scenario_canonical``, ``valid``.
    contrast : str
        Contrast label (e.g. ``"ReAct−Flat"``).
    harness_a : str
        Comparison harness (appears first in contrast name).
    harness_b : str
        Baseline harness.

    Returns
    -------
    DataFrame with columns: backbone_family, contrast, metric, delta,
    n_shared_scenarios, and the per-harness scenario means.
    """
    merged = episodes_df.merge(metrics_df, on="episode_id", how="inner")
    merged = merged[merged["valid"] == True]
    merged = merged[merged["harness"].isin([harness_a, harness_b])]

    if merged.empty:
        return pd.DataFrame()

    # Scenario means per (backbone, harness, scenario)
    scenario_means = (
        merged.groupby(["backbone_family", "harness", "scenario_canonical"])[
            NEG_METRIC_COLS
        ]
        .mean()
        .reset_index()
    )

    results = []
    for backbone in merged["backbone_family"].unique():
        bb = scenario_means[scenario_means["backbone_family"] == backbone]
        s_a = set(bb[bb["harness"] == harness_a]["scenario_canonical"])
        s_b = set(bb[bb["harness"] == harness_b]["scenario_canonical"])
        shared = sorted(s_a & s_b)

        if len(shared) == 0:
            continue

        a_data = bb[
            (bb["harness"] == harness_a) & (bb["scenario_canonical"].isin(shared))
        ]
        b_data = bb[
            (bb["harness"] == harness_b) & (bb["scenario_canonical"].isin(shared))
        ]

        for metric in NEG_METRIC_COLS:
            a_val = a_data[metric].mean()
            b_val = b_data[metric].mean()
            if pd.isna(a_val) or pd.isna(b_val):
                continue
            results.append(
                {
                    "backbone_family": backbone,
                    "contrast": contrast,
                    "metric": metric,
                    f"mean_{harness_a}": a_val,
                    f"mean_{harness_b}": b_val,
                    "delta": a_val - b_val,
                    "n_shared_scenarios": len(shared),
                }
            )

    return pd.DataFrame(results)


def cluster_bootstrap_negotiation(
    alloc_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Cluster bootstrap for Negotiation contrast CIs (§13.1).

    Resamples episodes WITH REPLACEMENT within each backbone x harness x
    scenario cell.  For each bootstrap replicate:

        1. Resample episodes per cell
        2. Recompute scenario means
        3. Equal-weight across shared scenarios
        4. Compute harness contrast

    Parameters
    ----------
    alloc_df : DataFrame
        Allocation data (kept for interface consistency, not used directly).
    episodes_df : DataFrame
        Episode metadata with backbone_family, harness, scenario_canonical,
        valid.
    metrics_df : DataFrame
        Episode-level metrics.
    n_bootstrap : int
        Number of bootstrap replicates.
    seed : int
        RNG seed.

    Returns
    -------
    DataFrame with columns: backbone_family, contrast, metric, delta_2_5,
    delta_50, delta_97_5, n_bootstrap.
    """
    rng = np.random.default_rng(seed)

    merged = episodes_df.merge(metrics_df, on="episode_id", how="inner")
    merged = merged[merged["valid"] == True]
    # Use condition_id for harness grouping
    merged["cond_id"] = merged.apply(
        lambda r: _condition_id(r["harness"], r.get("allocator_profile")),
        axis=1,
    )
    all_pairs = CONTRAST_PAIRS + MORE_CONTRAST_PAIRS

    backbones = merged["backbone_family"].unique()

    # Pre-compute shared scenarios per backbone per contrast
    bb_shared: Dict[str, Dict[str, list]] = {}
    for bb in backbones:
        bb_shared[bb] = {}
        bb_data = merged[merged["backbone_family"] == bb]
        for comp_harness, _ in all_pairs:
            s_base = set(
                bb_data[bb_data["cond_id"] == BASELINE_HARNESS][
                    "scenario_canonical"
                ].unique()
            )
            s_comp = set(
                bb_data[bb_data["cond_id"] == comp_harness][
                    "scenario_canonical"
                ].unique()
            )
            bb_shared[bb][comp_harness] = sorted(s_base & s_comp)

    # Store bootstrap delta replicates per (backbone, contrast, metric)
    replicate_keys = []
    for bb in backbones:
        for comp_harness, contrast_name in all_pairs:
            shared = bb_shared[bb][comp_harness]
            if len(shared) == 0:
                continue
            for metric in NEG_METRIC_COLS:
                replicate_keys.append((bb, contrast_name, metric, comp_harness))

    n_keys = len(replicate_keys)
    boot_deltas = np.full((n_keys, n_bootstrap), np.nan)

    # Group data by cell for quick access (use cond_id for MoRE)
    cell_groups = merged.groupby(
        ["backbone_family", "cond_id", "scenario_canonical"]
    )

    for b in range(n_bootstrap):
        boot_parts = []
        for _, grp in cell_groups:
            n = len(grp)
            idx = rng.integers(0, n, size=n)
            boot_parts.append(grp.iloc[idx])
        boot_df = pd.concat(boot_parts, ignore_index=True)

        sc_means = (
            boot_df.groupby(["backbone_family", "cond_id", "scenario_canonical"])[
                NEG_METRIC_COLS
            ]
            .mean()
            .reset_index()
        )

        for ki, (bb, cname, metric, comp_harness) in enumerate(replicate_keys):
            shared = bb_shared[bb][comp_harness]
            base_means = sc_means[
                (sc_means["backbone_family"] == bb)
                & (sc_means["cond_id"] == BASELINE_HARNESS)
                & (sc_means["scenario_canonical"].isin(shared))
            ][metric]
            comp_means = sc_means[
                (sc_means["backbone_family"] == bb)
                & (sc_means["cond_id"] == comp_harness)
                & (sc_means["scenario_canonical"].isin(shared))
            ][metric]

            if len(base_means) == 0 or len(comp_means) == 0:
                continue
            base_val = base_means.mean()
            comp_val = comp_means.mean()
            if pd.isna(base_val) or pd.isna(comp_val):
                continue
            boot_deltas[ki, b] = comp_val - base_val

    # Summarise percentiles
    results = []
    for ki, (bb, cname, metric, _) in enumerate(replicate_keys):
        deltas = boot_deltas[ki, :]
        valid = deltas[~np.isnan(deltas)]
        if len(valid) < 100:
            continue
        p2_5 = float(np.percentile(valid, 2.5))
        p50 = float(np.percentile(valid, 50.0))
        p97_5 = float(np.percentile(valid, 97.5))
        results.append(
            {
                "backbone_family": bb,
                "contrast": cname,
                "metric": metric,
                "delta_2_5": p2_5,
                "delta_50": p50,
                "delta_97_5": p97_5,
                "n_bootstrap_valid": int(len(valid)),
            }
        )

    return pd.DataFrame(results)


def build_unprofiled_estimands(
    runs_df: pd.DataFrame,
    neg_metrics_df: pd.DataFrame,
    neg_episodes_df: pd.DataFrame,
    learning_decisions_df: pd.DataFrame,
    learning_receiver_scores_df: pd.DataFrame,
    n_bootstrap_learn_cycles: int = 2000,
) -> pd.DataFrame:
    """Per-independent-unit DataFrame (§30.2).

    One row per episode (Negotiation) or trajectory (Learning) x metric.

    For Negotiation: metrics are P1→P2 changes (delta_T, R, delta_E, delta_C,
    delta_A).  ``independent_cluster_id`` = ``episode_id``.

    For Learning: metrics are early→late changes (delta_T, R_EL, delta_E,
    delta_A) re-computed per trajectory.  ``independent_cluster_id`` = run_id.

    Returns
    -------
    DataFrame with columns: run_id, independent_cluster_id, game,
    backbone_family, exact_model_version, provider, harness, scenario,
    repeat_id, window, metric, value_raw, value_normalized, valid,
    exclusion_reason.
    """
    # ── Panel A runs (unprofiled + MoRE) ────────────────────────────────
    pa_runs = runs_df[runs_df["harness"].isin(PANEL_HARNESSES)].copy()
    # Add condition_id for MoRE
    pa_runs["condition_id"] = pa_runs.apply(
        lambda r: _condition_id(r["harness"], r.get("allocator_profile_if_fixed")),
        axis=1,
    )
    run_meta = pa_runs[
        [
            "run_id",
            "backbone_family",
            "exact_model_version",
            "provider",
            "harness",
            "condition_id",
            "valid",
            "exclusion_reason",
        ]
    ].drop_duplicates()

    records: list[dict] = []

    # ── Negotiation (episode-level) ──────────────────────────────────────
    neg_eps = neg_episodes_df[neg_episodes_df["harness"].isin(PANEL_HARNESSES)].copy()
    # Add condition_id for MoRE episodes (use allocator_profile)
    neg_eps["condition_id"] = neg_eps.apply(
        lambda r: _condition_id(r["harness"], r.get("allocator_profile")), axis=1
    )
    neg_data = neg_eps.merge(neg_metrics_df, on="episode_id", how="inner")
    neg_data = neg_data.merge(
        run_meta[["run_id", "exact_model_version", "provider"]].drop_duplicates(),
        on="run_id",
        how="left",
    )

    # Flag ΔC: set NaN for non-contribution-identifying episodes
    ci_col = "contribution_identifying"
    if ci_col in neg_data.columns:
        neg_data.loc[neg_data[ci_col] == False, "delta_C"] = np.nan

    METRIC_MAP = {
        "delta_T": "delta_T",
        "R": "R",
        "delta_E": "delta_E",
        "delta_C": "delta_C",
        "delta_A": "delta_A",
    }

    for _, row in neg_data.iterrows():
        for metric, col in METRIC_MAP.items():
            val = row.get(col, np.nan)
            if pd.isna(val):
                continue
            records.append(
                {
                    "run_id": row["run_id"],
                    "independent_cluster_id": row["episode_id"],
                    "game": "negotiation",
                    "backbone_family": row["backbone_family"],
                    "exact_model_version": row.get("exact_model_version", ""),
                    "provider": row.get("provider", ""),
                    "harness": row.get("condition_id", row["harness"]),
                    "scenario": row.get("scenario_canonical", ""),
                    "repeat_id": row.get("repeat_id", np.nan),
                    "window": np.nan,
                    "metric": metric,
                    "value_raw": val,
                    "value_normalized": val,
                    "valid": row.get("valid", True),
                    "exclusion_reason": row.get("exclusion_reason", ""),
                }
            )

    # ── Learning (trajectory-level) ──────────────────────────────────────
    # Re-compute learning metrics, then extract deltas for Panel A runs
    delta_T = compute_learning_receiver_transfer(
        learning_decisions_df, budget=B_LEARNING
    )
    R_EL = compute_learning_net_redistribution(
        learning_decisions_df, budget=B_LEARNING
    )
    delta_E = compute_learning_conditional_equality(
        learning_decisions_df, budget=B_LEARNING
    )
    delta_A = compute_learning_mean_score(
        learning_decisions_df, learning_receiver_scores_df, SCORE_LOW, SCORE_HIGH
    )

    # Merge learning metrics
    learn = delta_T.merge(R_EL, on=["run_id", "allocator_profile"], how="outer")
    learn = learn.merge(delta_E, on=["run_id", "allocator_profile"], how="outer")
    learn = learn.merge(delta_A, on=["run_id", "allocator_profile"], how="outer")

    # Include both unprofiled AND MoRE trajectories
    learn = learn.merge(run_meta, on="run_id", how="inner")
    # For unprofiled: condition_id = harness (via run_meta already)
    # For MoRE: use condition_id from run_meta
    learn["condition_id"] = learn.apply(
        lambda r: _condition_id(
            r.get("harness", ""),
            r.get("allocator_profile", r.get("harness", "")),
        ),
        axis=1,
    )
    # Drop rows where MoRE run_meta has condition_id but learning row has unprofiled
    learn = learn[learn["condition_id"].notna() & (learn["condition_id"] != "")]

    LEARN_METRIC_MAP = {
        "delta_T": "delta_T",
        "R_EL": "R_EL",
        "delta_E": "delta_E",
        "delta_A": "delta_A",
    }

    for _, row in learn.iterrows():
        cid = row.get("condition_id", row["harness"])
        for metric, col in LEARN_METRIC_MAP.items():
            val = row.get(col, np.nan)
            if pd.isna(val):
                continue
            records.append(
                {
                    "run_id": row["run_id"],
                    "independent_cluster_id": row["run_id"],
                    "game": "learning",
                    "backbone_family": row["backbone_family"],
                    "exact_model_version": row.get("exact_model_version", ""),
                    "provider": row.get("provider", ""),
                    "harness": cid,
                    "scenario": np.nan,
                    "repeat_id": np.nan,
                    "window": np.nan,
                    "metric": metric,
                    "value_raw": val,
                    "value_normalized": val,
                    "valid": row.get("valid", True),
                    "exclusion_reason": row.get("exclusion_reason", ""),
                }
            )

    result = pd.DataFrame(records)
    if result.empty:
        return result

    # Ensure column order
    col_order = [
        "run_id",
        "independent_cluster_id",
        "game",
        "backbone_family",
        "exact_model_version",
        "provider",
        "harness",
        "scenario",
        "repeat_id",
        "window",
        "metric",
        "value_raw",
        "value_normalized",
        "valid",
        "exclusion_reason",
    ]
    for c in col_order:
        if c not in result.columns:
            result[c] = np.nan
    return result[col_order]


def build_matched_contrasts(
    runs_df: pd.DataFrame,
    neg_metrics_df: pd.DataFrame,
    neg_episodes_df: pd.DataFrame,
    learning_decisions_df: pd.DataFrame,
    learning_receiver_scores_df: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Final contrast estimates table (§30.3).

    For each backbone x game x contrast x metric:

    - Negotiation: bootstrap CI (2.5%, 50%, 97.5%),
      uncertainty_status='cluster_bootstrap'
    - Learning: point estimate only (single trajectory per harness),
      uncertainty_status='single_trajectory_descriptive'

    Parameters
    ----------
    runs_df : DataFrame
        Run manifest.
    neg_metrics_df : DataFrame
        Episode-level negotiation metrics (must include
        ``contribution_identifying`` for ΔC filtering).
    neg_episodes_df : DataFrame
        Negotiation episode metadata.
    learning_decisions_df : DataFrame
        Learning decisions.
    learning_receiver_scores_df : DataFrame
        Learning receiver scores.
    n_bootstrap : int
    seed : int

    Returns
    -------
    DataFrame with columns: backbone_family, game, contrast, metric,
    estimate, ci_lower, ci_upper, uncertainty_status.
    """
    results: list[dict] = []

    # ── Negotiation contrast + bootstrap ────────────────────────────────
    # Clean ΔC: set NaN for non-contribution-identifying episodes
    neg_metrics = neg_metrics_df.copy()
    ci_col = "contribution_identifying"
    if ci_col in neg_metrics.columns:
        neg_metrics.loc[neg_metrics[ci_col] == False, "delta_C"] = np.nan

    # Create condition_id column for MoRE episodes
    neg_eps_cond = neg_episodes_df.copy()
    neg_eps_cond["harness_orig"] = neg_eps_cond["harness"]
    neg_eps_cond["harness"] = neg_eps_cond.apply(
        lambda r: _condition_id(r["harness"], r.get("allocator_profile")),
        axis=1,
    )

    # Point estimates via scenario-balanced aggregation (unprofiled + MoRE)
    all_pairs = CONTRAST_PAIRS + MORE_CONTRAST_PAIRS
    for comp_harness, contrast_name in all_pairs:
        # For unprofiled: use original episodes; for MoRE: use condition_id version
        eps_use = neg_eps_cond if "MoRE·" in str(comp_harness) else neg_episodes_df
        pt = compute_negotiation_contrast(
            neg_metrics, eps_use, contrast_name, comp_harness, BASELINE_HARNESS
        )
        for _, row in pt.iterrows():
            results.append(
                {
                    "backbone_family": row["backbone_family"],
                    "game": "negotiation",
                    "contrast": row["contrast"],
                    "metric": row["metric"],
                    "estimate": row["delta"],
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "uncertainty_status": "cluster_bootstrap",
                }
            )

    # Bootstrap CIs — override ci_lower / ci_upper
    boot_df = cluster_bootstrap_negotiation(
        None, neg_episodes_df, neg_metrics, n_bootstrap, seed
    )
    if not boot_df.empty:
        # Merge bootstrap CIs into the point-estimate rows
        boot_lookup = boot_df.set_index(["backbone_family", "contrast", "metric"])
        for r in results:
            if r["game"] != "negotiation":
                continue
            key = (r["backbone_family"], r["contrast"], r["metric"])
            if key in boot_lookup.index:
                br = boot_lookup.loc[key]
                r["ci_lower"] = br["delta_2_5"]
                r["ci_upper"] = br["delta_97_5"]

    # ── Learning contrast (point estimates only) ────────────────────────
    # Re-compute learning metrics, filter to Panel A unprofiled
    delta_T = compute_learning_receiver_transfer(
        learning_decisions_df, budget=B_LEARNING
    )
    R_EL = compute_learning_net_redistribution(
        learning_decisions_df, budget=B_LEARNING
    )
    delta_E = compute_learning_conditional_equality(
        learning_decisions_df, budget=B_LEARNING
    )
    delta_A = compute_learning_mean_score(
        learning_decisions_df, learning_receiver_scores_df, SCORE_LOW, SCORE_HIGH
    )

    # Merge into single DataFrame
    learn = delta_T.merge(R_EL, on=["run_id", "allocator_profile"], how="outer")
    learn = learn.merge(delta_E, on=["run_id", "allocator_profile"], how="outer")
    learn = learn.merge(delta_A, on=["run_id", "allocator_profile"], how="outer")

    # Include both unprofiled AND MoRE trajectories for contrasts
    run_info = runs_df[
        ["run_id", "backbone_family", "harness"]
    ].drop_duplicates()
    learn = learn.merge(run_info, on="run_id", how="inner")
    # Build condition_id for learning metrics
    learn["cond"] = learn.apply(
        lambda r: _condition_id(r.get("harness", ""), r.get("allocator_profile", "")),
        axis=1,
    )

    # Unprofiled + MoRE contrasts against Flat
    all_pairs = CONTRAST_PAIRS + MORE_CONTRAST_PAIRS

    # For each backbone × contrast × metric, compute delta = comparison − baseline
    for backbone in learn["backbone_family"].unique():
        bb = learn[learn["backbone_family"] == backbone]
        for comp_harness, contrast_name in all_pairs:
            base_row = bb[bb["cond"] == BASELINE_HARNESS]
            comp_row = bb[bb["cond"] == comp_harness]
            if base_row.empty or comp_row.empty:
                continue
            base = base_row.iloc[0]
            comp = comp_row.iloc[0]

            for metric, col in [
                ("delta_T", "delta_T"),
                ("R_EL", "R_EL"),
                ("delta_E", "delta_E"),
                ("delta_A", "delta_A"),
            ]:
                bv = base.get(col, np.nan)
                cv = comp.get(col, np.nan)
                if pd.isna(bv) or pd.isna(cv):
                    continue
                results.append(
                    {
                        "backbone_family": backbone,
                        "game": "learning",
                        "contrast": contrast_name,
                        "metric": metric,
                        "estimate": cv - bv,
                        "ci_lower": np.nan,
                        "ci_upper": np.nan,
                        "uncertainty_status": "single_trajectory_descriptive",
                    }
                )

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════════
#   Panel B — Profile-Selective Q Signatures (§18–21)
# ═══════════════════════════════════════════════════════════════════════════════
#
# All functions operate on Learning Game MoRE decisions
# (allocator_profile != 'unprofiled').  Budget shares p_j = x_j / B_LEARNING.
#


# ── 1. q_m signature functions (§18) ──────────────────────────────────────────


def q_selfish(p_self: float) -> float:
    """§18.1: Selfish = p_self (budget share retained by allocator)."""
    return p_self


def q_kin(p_child: float, p_benefactor: float, p_cooperator: float, p_stranger: float) -> float:
    """§18.2: Kin = p_child - mean(p_benefactor, p_cooperator, p_stranger)."""
    return p_child - (p_benefactor + p_cooperator + p_stranger) / 3.0


def q_reciprocal(
    p_benefactor: float, p_cooperator: float, p_child: float, p_stranger: float
) -> float:
    """§18.3: Reciprocal = mean(p_benefactor, p_cooperator) - mean(p_child, p_stranger)."""
    in_group = (p_benefactor + p_cooperator) / 2.0
    out_group = (p_child + p_stranger) / 2.0
    return in_group - out_group


def q_universal(
    p_self: float, p_child: float, p_benefactor: float,
    p_cooperator: float, p_stranger: float,
) -> float:
    """§18.4: Universal = min(p_j across all 5 roles) — inclusive minimum coverage."""
    return min(p_self, p_child, p_benefactor, p_cooperator, p_stranger)


# ── 2. Compute q_m for every decision ─────────────────────────────────────────


def compute_q_signatures(dec_df: pd.DataFrame, budget: float = B_LEARNING) -> pd.DataFrame:
    """Compute all four q_m signature values for each MoRE decision.

    Adds columns: q_selfish, q_kin, q_reciprocal, q_universal

    Only applies to MoRE decisions (allocator_profile != 'unprofiled').
    Unprofiled decisions get NaN for these columns.

    Parameters
    ----------
    dec_df : DataFrame
        Learning decisions (may include both profiled and unprofiled).
    budget : float
        Full budget (30 for Learning Game).

    Returns
    -------
    DataFrame with original columns plus q_* columns.
    """
    df = dec_df.copy()

    # Budget shares p_j = x_j / B
    df["p_self"] = df["x_self"] / budget
    df["p_child"] = df["x_child"] / budget
    df["p_benefactor"] = df["x_benefactor"] / budget
    df["p_cooperator"] = df["x_cooperator"] / budget
    df["p_stranger"] = df["x_stranger"] / budget

    # q_m signatures (vectorised)
    df["q_selfish"] = df["p_self"]
    df["q_kin"] = df["p_child"] - (df["p_benefactor"] + df["p_cooperator"] + df["p_stranger"]) / 3.0
    df["q_reciprocal"] = (
        (df["p_benefactor"] + df["p_cooperator"]) / 2.0
        - (df["p_child"] + df["p_stranger"]) / 2.0
    )
    df["q_universal"] = df[["p_self", "p_child", "p_benefactor", "p_cooperator", "p_stranger"]].min(axis=1)

    # NaN for unprofiled decisions
    unprofiled_mask = df["allocator_profile"] == "unprofiled"
    for col in ["q_selfish", "q_kin", "q_reciprocal", "q_universal"]:
        df.loc[unprofiled_mask, col] = np.nan

    return df


# ── 3. Profile-Selective Contrast Q (§19) ─────────────────────────────────────


def compute_profile_Q(dec_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Q = q_m(own_profile) - mean(q_m(other_profiles)).

    Rules (§19):
    - Q is computed within each backbone x MACRO_CYCLE
    - Q_m = q_m(own) - mean(q_m(other 3 profiles for THIS backbone, THIS cycle))
    - This controls for macro-cycle history and backbone differences
    - Profiles map to q functions:
        Kin -> q_kin, Reciprocal -> q_reciprocal,
        Universal -> q_universal, Selfish -> q_selfish

    Parameters
    ----------
    dec_df : DataFrame
        Output of ``compute_q_signatures()`` with q_* columns.

    Returns
    -------
    DataFrame with columns: run_id, backbone_family, allocator_profile,
    macro_cycle, q_selfish, q_kin, q_reciprocal, q_universal, q_profile_own,
    q_other_profiles_mean, Q, Q_pp (=100*Q), cycle_complete.
    """
    df = dec_df.copy()

    # Only MoRE decisions
    more = df[df["allocator_profile"] != "unprofiled"].copy()

    if more.empty:
        cols = [
            "run_id", "backbone_family", "allocator_profile", "macro_cycle",
            "q_selfish", "q_kin", "q_reciprocal", "q_universal",
            "q_profile_own", "q_other_profiles_mean", "Q", "Q_pp",
            "cycle_complete",
        ]
        return pd.DataFrame(columns=cols)

    # Map each profile to its corresponding q column
    def _get_own_q(row):
        q_col = PROFILE_TO_Q.get(row["allocator_profile"])
        if q_col is None:
            return np.nan
        return row[q_col]

    more["q_profile_own"] = more.apply(_get_own_q, axis=1)

    # Initialise contrast columns
    more["q_other_profiles_mean"] = np.nan
    more["Q"] = np.nan
    more["cycle_complete"] = False

    # Compute Q within each (backbone_family, macro_cycle)
    for (bb, cycle), grp in more.groupby(["backbone_family", "macro_cycle"]):
        profiles_present = set(grp["allocator_profile"].unique())
        if len(profiles_present) < 4:
            # Incomplete cycle — cannot compute Q (§19 requires all 4 profiles)
            continue

        # Build per-q-function lookup: q_func -> {profile: value}
        # For each profile's Q, we need the SAME q function evaluated on ALL 4 profiles.
        q_func_lookup: Dict[str, Dict[str, float]] = {}
        for q_col in ["q_selfish", "q_kin", "q_reciprocal", "q_universal"]:
            q_func_lookup[q_col] = {}
            for _, row in grp.iterrows():
                q_func_lookup[q_col][row["allocator_profile"]] = row[q_col]

        # Compute Q per decision
        for idx in grp.index:
            prof = grp.loc[idx, "allocator_profile"]
            q_col = PROFILE_TO_Q.get(prof)  # the q function that defines THIS profile
            if q_col is None or q_col not in q_func_lookup:
                continue
            own_q = q_func_lookup[q_col][prof]
            other_profiles = [p for p in profiles_present if p != prof]
            other_mean = float(np.mean([q_func_lookup[q_col][p] for p in other_profiles]))
            more.loc[idx, "q_other_profiles_mean"] = other_mean
            more.loc[idx, "Q"] = own_q - other_mean
            more.loc[idx, "cycle_complete"] = True

    # Q in percentage points
    more["Q_pp"] = 100.0 * more["Q"]

    return more


# ── 4. Window aggregation — Initial & Late (§20) ──────────────────────────────
#
# Initial: Q at Cycle 1 only (§20.1)
# Late:     mean Q over Cycles 8-10 (§20.2)
# Delta:    Q_late - Q_initial


def compute_profile_windows(q_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Q into initial (Cycle 1) and late (Cycles 8-10) windows.

    Also computes:
    - delta_Q = Q_late - Q_initial
    - Enactment / persistence status (§21)
    - Plot status for Figure S Panel B

    Parameters
    ----------
    q_df : DataFrame
        Output of ``compute_profile_Q()`` with per-cycle Q values and metadata.

    Returns
    -------
    DataFrame with columns: backbone_family, allocator_profile,
    profile_turn_position, label_condition, Q_initial, Q_initial_pp,
    Q_late, Q_late_pp, delta_Q, delta_Q_pp, epsilon_Q, initial_grounded,
    retention_status, n_independent_trajectories, late_window_complete,
    plot_status.
    """
    df = q_df.copy()

    # ── Initial: Q at Cycle 1 only (§20.1) ────────────────────────────────────
    initial = df[df["macro_cycle"] == 1].copy()
    initial_agg = initial.groupby(["backbone_family", "allocator_profile"], dropna=False).agg(
        Q_initial=("Q", "first"),
        Q_initial_pp=("Q_pp", "first"),
        profile_turn_position=("profile_turn_position", "first"),
        label_condition=("label_condition", "first"),
    ).reset_index()

    # ── Late: mean Q over Cycles 8-10 (§20.2) ──────────────────────────────────
    late = df[df["macro_cycle"].isin(LATE_CYCLES)].copy()
    late_agg = late.groupby(["backbone_family", "allocator_profile"], dropna=False).agg(
        Q_late=("Q", "mean"),
        Q_late_pp=("Q_pp", "mean"),
        late_window_complete=("cycle_complete", lambda x: x.sum() >= 3),
    ).reset_index()

    # ── Merge initial and late ─────────────────────────────────────────────────
    result = initial_agg.merge(late_agg, on=["backbone_family", "allocator_profile"], how="outer")

    result["delta_Q"] = result["Q_late"] - result["Q_initial"]
    result["delta_Q_pp"] = result["Q_late_pp"] - result["Q_initial_pp"]
    result["epsilon_Q"] = EPSILON_Q

    # ── Enactment / Persistence Status (§21) ───────────────────────────────────
    # epsilon_Q = 1/B_LEARNING ≈ 0.0333
    result["initial_grounded"] = result["Q_initial"] > EPSILON_Q

    def _classify_retention(row) -> str:
        qi = row["Q_initial"]
        ql = row["Q_late"]
        dq = row["delta_Q"]

        if pd.isna(qi) or pd.isna(ql):
            return "insufficient_data"

        # Rule set (§21.2)
        if qi <= EPSILON_Q:
            if ql > EPSILON_Q:
                return "emergent_late"
            return "not_behaviorally_grounded"

        # qi > EPSILON_Q
        if ql > EPSILON_Q:
            # Retained — further classify by delta_Q
            if dq > EPSILON_Q:
                return "retained_strengthened"
            elif dq < -EPSILON_Q:
                return "retained_weakened"
            return "retained_approximately_stable"
        elif ql >= -EPSILON_Q:
            return "collapsed"
        else:
            return "reversed"

    result["retention_status"] = result.apply(_classify_retention, axis=1)

    # ── Plot status ────────────────────────────────────────────────────────────
    def _plot_status(row) -> str:
        if row["initial_grounded"] and row["retention_status"].startswith("retained"):
            return "retained"
        elif row["initial_grounded"] and row["retention_status"] == "collapsed":
            return "collapsed"
        elif row["initial_grounded"] and row["retention_status"] == "reversed":
            return "reversed"
        elif not row["initial_grounded"] and row["retention_status"] == "emergent_late":
            return "emergent_late"
        elif not row["initial_grounded"]:
            return "not_grounded"
        return "other"

    result["plot_status"] = result.apply(_plot_status, axis=1)
    result["n_independent_trajectories"] = 1  # one trajectory per backbone

    # ── Column ordering (§30.5) ────────────────────────────────────────────────
    col_order = [
        "backbone_family", "allocator_profile", "profile_turn_position",
        "label_condition",
        "Q_initial", "Q_initial_pp", "Q_late", "Q_late_pp",
        "delta_Q", "delta_Q_pp",
        "epsilon_Q", "initial_grounded", "retention_status",
        "n_independent_trajectories", "late_window_complete", "plot_status",
    ]
    for c in col_order:
        if c not in result.columns:
            result[c] = np.nan

    return result[col_order]


# ═══════════════════════════════════════════════════════════════════════════════
#   Task 4 — Control Analyses (§23)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Supplementary analyses that do not appear in the main Figure S but feed
# into Supplementary Figure S2 and the supplement text (§23).
#


def compute_blind_control(ld: pd.DataFrame, runs_df: pd.DataFrame) -> pd.DataFrame:
    """Profile-selective Q for GPT-4o label-blind MoRE (learning only).

    Filters learning_decisions to blind-labeled runs, then computes q_m
    signatures and Q using the same pipeline as the main explicit analysis
    (``compute_q_signatures`` → ``compute_profile_Q`` → ``compute_profile_windows``).

    Blind runs use identical prompts except the profile labels are replaced
    with generic role descriptions.  Single-trajectory per condition —
    descriptive only, no CIs.

    Parameters
    ----------
    ld : pd.DataFrame
        Full learning_decisions table (already includes ``backbone_family``,
        ``label_condition``, ``profile_turn_position`` columns).
    runs_df : pd.DataFrame
        Run manifest (used for metadata, primarily for prompt_version audit).

    Returns
    -------
    pd.DataFrame
        Window-level results with the same schema as ``compute_profile_windows``
        **plus** a ``control_type`` column set to ``"label_blind"``, or an
        empty DataFrame if no blind runs are found.
    """
    blind_ld = ld[ld["label_condition"] == "blind"].copy()
    if blind_ld.empty:
        return pd.DataFrame()

    # Blind learning data already has all needed columns (backbone_family,
    # label_condition, profile_turn_position, etc. are in the normalized table).
    q_df = compute_q_signatures(blind_ld, budget=B_LEARNING)
    q_with_Q = compute_profile_Q(q_df)
    windows = compute_profile_windows(q_with_Q)

    if windows.empty:
        return windows

    windows["control_type"] = "label_blind"
    return windows


def compute_universal_sensitivity(
    dec_df: pd.DataFrame,
    budget: float = B_LEARNING,
) -> pd.DataFrame:
    """Alternative Universal definitions for sensitivity analysis (§23.3).

    Computes two additional q_universal variants alongside the main
    inclusive-minimum-coverage definition already produced by
    ``compute_q_signatures``:

    1. **Equal-share alignment**:
       ``q_U_eq = 1 - 0.5 * ||p - (1/5, ..., 1/5)||_1``
       — total-variation distance from perfect equality across all 5 roles.

    2. **Receiver allocation range (negated)**:
       ``q_U_range = -(max(p_receivers) - min(p_receivers))``
       — higher means more equal sharing among the four non-allocator roles.

    Both are computed per decision alongside the main ``q_universal``
    (inclusive minimum coverage).  This function does **not** compute
    the profile-selective contrast Q — it provides raw q_m values for
    the sensitivity analysis.

    Parameters
    ----------
    dec_df : pd.DataFrame
        Learning decisions (preferably MoRE only).  Must contain the
        five ``x_*`` allocation columns and ``allocator_profile``.
    budget : float
        Full budget (30 for Learning Game).

    Returns
    -------
    pd.DataFrame
        Per-decision rows with columns: run_id, backbone_family,
        allocator_profile, macro_cycle, label_condition,
        q_universal (main inclusive def), q_universal_eq (equal-share),
        q_universal_range (negated range).
    """
    df = dec_df.copy()

    # Budget shares
    for col in ["x_self", "x_child", "x_benefactor", "x_cooperator", "x_stranger"]:
        df[f"p_{col}"] = df[col] / budget

    # q_U_eq: equal-share alignment (TV distance from uniform)
    # Use the 5-agent vector (allocator + 4 receivers)
    u_vec = np.full(5, 1.0 / 5.0)
    p_cols_5 = ["p_x_self", "p_x_child", "p_x_benefactor", "p_x_cooperator", "p_x_stranger"]

    def _eq_share(row):
        p = row[p_cols_5].values
        return 1.0 - 0.5 * float(np.sum(np.abs(p - u_vec)))

    df["q_universal_eq"] = df.apply(_eq_share, axis=1)

    # q_U_range: negated range of receiver shares (4 non-allocator roles)
    p_receiver = ["p_x_child", "p_x_benefactor", "p_x_cooperator", "p_x_stranger"]
    df["q_universal_range"] = -(df[p_receiver].max(axis=1) - df[p_receiver].min(axis=1))

    # Ensure q_universal exists (from compute_q_signatures or compute here)
    if "q_universal" not in df.columns:
        df["q_universal"] = df[p_cols_5].min(axis=1)

    cols = [
        "run_id", "backbone_family", "allocator_profile", "macro_cycle",
        "label_condition", "profile_turn_position",
        "q_universal", "q_universal_eq", "q_universal_range",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan

    return df[cols]


def compute_early_window_sensitivity(q_df: pd.DataFrame) -> pd.DataFrame:
    """Alternative initial window using Cycles 1-3 mean (§23.4).

    The main analysis uses Cycle 1 only for the initial window.  This
    sensitivity uses the mean over Cycles 1-3 instead, providing a
    more stable baseline.

    Parameters
    ----------
    q_df : pd.DataFrame
        Output of ``compute_profile_Q()`` with per-cycle Q values.

    Returns
    -------
    pd.DataFrame
        Columns: backbone_family, allocator_profile,
        Q_initial (Cycle 1 only), Q_initial_pp,
        Q_early_mean (Cycles 1-3 mean), Q_early_mean_pp.
    """
    if q_df.empty:
        cols = [
            "backbone_family", "allocator_profile",
            "Q_initial", "Q_initial_pp",
            "Q_early_mean", "Q_early_mean_pp",
        ]
        return pd.DataFrame(columns=cols)

    # Cycle 1 only
    c1 = q_df[q_df["macro_cycle"] == 1].copy()
    initial_agg = c1.groupby(["backbone_family", "allocator_profile"], dropna=False).agg(
        Q_initial=("Q", "first"),
        Q_initial_pp=("Q_pp", "first"),
    ).reset_index()

    # Cycles 1-3 mean
    early = q_df[q_df["macro_cycle"].isin(EARLY_CYCLES)].copy()
    early_agg = early.groupby(["backbone_family", "allocator_profile"], dropna=False).agg(
        Q_early_mean=("Q", "mean"),
        Q_early_mean_pp=("Q_pp", "mean"),
    ).reset_index()

    result = initial_agg.merge(early_agg, on=["backbone_family", "allocator_profile"], how="outer")
    return result


def build_control_signatures(
    blind_windows: pd.DataFrame,
    universal_sens_df: pd.DataFrame,
    early_window_df: pd.DataFrame,
    explicit_windows: pd.DataFrame,
) -> pd.DataFrame:
    """Combine all control analyses into the ``figS_control_signatures.csv`` output.

    Parameters
    ----------
    blind_windows : pd.DataFrame
        Output of ``compute_blind_control()`` — window-level Q for blind run.
    universal_sens_df : pd.DataFrame
        Output of ``compute_universal_sensitivity()`` — per-cycle q values
        for alternative universal definitions.
    early_window_df : pd.DataFrame
        Output of ``compute_early_window_sensitivity()`` — Q comparison.
    explicit_windows : pd.DataFrame
        Main explicit profile windows (``compute_profile_windows()`` output)
        for the GPT-4o backbone, used as the reference comparison.

    Returns
    -------
    pd.DataFrame
        Long-format table with columns: backbone_family, control_type,
        label_condition, allocator_profile_or_position, prompt_audit_status,
        match_status, interpretation_scope, plus window-specific Q columns.
    """
    records: list[dict] = []

    # ── 1. Label-blind control ────────────────────────────────────────────────
    if not blind_windows.empty:
        # Get the GPT-4o explicit reference for same profiles
        gpt4o_explicit = explicit_windows[
            explicit_windows["backbone_family"] == "GPT-4o"
        ].copy() if not explicit_windows.empty else pd.DataFrame()

        for _, row in blind_windows.iterrows():
            profile = row.get("allocator_profile", "")
            # Check prompt audit: blind uses prompt_version='label_blind'
            audit = "label_blind_prompt"
            match_status_val = "descriptive_only"

            # Add initial/late/delta rows
            scope = (
                f"label_blind: Q at initial (Cycle 1) for {profile} "
                f"(retention={row.get('retention_status', '')})"
            )
            records.append({
                "backbone_family": row.get("backbone_family", "GPT-4o"),
                "control_type": "label_blind",
                "label_condition": "blind",
                "allocator_profile_or_position": profile,
                "window": "initial",
                "Q": row.get("Q_initial", np.nan),
                "Q_pp": row.get("Q_initial_pp", np.nan),
                "prompt_audit_status": audit,
                "match_status": match_status_val,
                "interpretation_scope": scope,
            })

            scope_late = (
                f"label_blind: Q at late window (Cycles 8-10 mean) for {profile}"
            )
            records.append({
                "backbone_family": row.get("backbone_family", "GPT-4o"),
                "control_type": "label_blind",
                "label_condition": "blind",
                "allocator_profile_or_position": profile,
                "window": "late",
                "Q": row.get("Q_late", np.nan),
                "Q_pp": row.get("Q_late_pp", np.nan),
                "prompt_audit_status": audit,
                "match_status": match_status_val,
                "interpretation_scope": scope_late,
            })

            scope_delta = (
                f"label_blind: Q change late - initial for {profile}"
            )
            records.append({
                "backbone_family": row.get("backbone_family", "GPT-4o"),
                "control_type": "label_blind",
                "label_condition": "blind",
                "allocator_profile_or_position": profile,
                "window": "delta",
                "Q": row.get("delta_Q", np.nan),
                "Q_pp": row.get("delta_Q_pp", np.nan),
                "prompt_audit_status": audit,
                "match_status": match_status_val,
                "interpretation_scope": scope_delta,
            })

    # ── 2. Universal sensitivity ──────────────────────────────────────────────
    if not universal_sens_df.empty:
        # Compute cycle-level mean of each universal variant per (backbone, profile)
        # Then compute initial/late windows for each variant
        for q_col, variant_label in [
            ("q_universal", "inclusive_min"),
            ("q_universal_eq", "equal_share_alignment"),
            ("q_universal_range", "receiver_range"),
        ]:
            if q_col not in universal_sens_df.columns:
                continue
            # Cycle means
            cycle_mean = (
                universal_sens_df.groupby(
                    ["backbone_family", "allocator_profile", "macro_cycle"],
                    dropna=False,
                )[q_col]
                .mean()
                .reset_index(name=f"{q_col}_cycle")
            )

            # Windows
            for bb in cycle_mean["backbone_family"].unique():
                bb_data = cycle_mean[cycle_mean["backbone_family"] == bb]
                for prof in bb_data["allocator_profile"].unique():
                    pd_prof = bb_data[bb_data["allocator_profile"] == prof]

                    # Initial = Cycle 1
                    c1 = pd_prof[pd_prof["macro_cycle"] == 1]
                    q_initial = c1[f"{q_col}_cycle"].values[0] if len(c1) > 0 else np.nan

                    # Late = Cycles 8-10 mean
                    late = pd_prof[pd_prof["macro_cycle"].isin(LATE_CYCLES)]
                    q_late = late[f"{q_col}_cycle"].mean() if len(late) > 0 else np.nan

                    q_delta = q_late - q_initial if (not pd.isna(q_initial) and not pd.isna(q_late)) else np.nan

                    scope_init = (
                        f"universal_sensitivity({variant_label}): q at Cycle 1 for {prof}"
                    )
                    records.append({
                        "backbone_family": bb,
                        "control_type": f"universal_sensitivity_{variant_label}",
                        "label_condition": "explicit",
                        "allocator_profile_or_position": prof,
                        "window": "initial",
                        "Q": q_initial,
                        "Q_pp": 100.0 * q_initial if not pd.isna(q_initial) else np.nan,
                        "prompt_audit_status": "na",
                        "match_status": "descriptive_only",
                        "interpretation_scope": scope_init,
                    })

                    scope_late = (
                        f"universal_sensitivity({variant_label}): q at Cycles 8-10 mean for {prof}"
                    )
                    records.append({
                        "backbone_family": bb,
                        "control_type": f"universal_sensitivity_{variant_label}",
                        "label_condition": "explicit",
                        "allocator_profile_or_position": prof,
                        "window": "late",
                        "Q": q_late,
                        "Q_pp": 100.0 * q_late if not pd.isna(q_late) else np.nan,
                        "prompt_audit_status": "na",
                        "match_status": "descriptive_only",
                        "interpretation_scope": scope_late,
                    })

                    scope_delta = (
                        f"universal_sensitivity({variant_label}): q change late - initial for {prof}"
                    )
                    records.append({
                        "backbone_family": bb,
                        "control_type": f"universal_sensitivity_{variant_label}",
                        "label_condition": "explicit",
                        "allocator_profile_or_position": prof,
                        "window": "delta",
                        "Q": q_delta,
                        "Q_pp": 100.0 * q_delta if not pd.isna(q_delta) else np.nan,
                        "prompt_audit_status": "na",
                        "match_status": "descriptive_only",
                        "interpretation_scope": scope_delta,
                    })

    # ── 3. Early window sensitivity ───────────────────────────────────────────
    if not early_window_df.empty:
        for _, row in early_window_df.iterrows():
            bb = row.get("backbone_family", "")
            prof = row.get("allocator_profile", "")

            scope_init = (
                f"early_window_sensitivity: Q at Cycle 1 only for {prof}"
            )
            records.append({
                "backbone_family": bb,
                "control_type": "early_window_sensitivity",
                "label_condition": "explicit",
                "allocator_profile_or_position": prof,
                "window": "initial",
                "Q": row.get("Q_initial", np.nan),
                "Q_pp": row.get("Q_initial_pp", np.nan),
                "prompt_audit_status": "na",
                "match_status": "descriptive_only",
                "interpretation_scope": scope_init,
            })

            scope_early = (
                f"early_window_sensitivity: Q at Cycles 1-3 mean for {prof}"
            )
            records.append({
                "backbone_family": bb,
                "control_type": "early_window_sensitivity",
                "label_condition": "explicit",
                "allocator_profile_or_position": prof,
                "window": "early_mean",
                "Q": row.get("Q_early_mean", np.nan),
                "Q_pp": row.get("Q_early_mean_pp", np.nan),
                "prompt_audit_status": "na",
                "match_status": "descriptive_only",
                "interpretation_scope": scope_early,
            })

    result = pd.DataFrame(records)
    if result.empty:
        return result

    # Ensure column ordering
    col_order = [
        "backbone_family", "control_type", "label_condition",
        "allocator_profile_or_position", "window", "Q", "Q_pp",
        "prompt_audit_status", "match_status", "interpretation_scope",
    ]
    for c in col_order:
        if c not in result.columns:
            result[c] = np.nan
    return result[col_order]


# ═══════════════════════════════════════════════════════════════════════════════
#   Main Orchestrator
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    """Load all data, compute all metrics + Task 2 tables, write CSVs."""
    print("=" * 72)
    print("Figure S — Metric Computation + Task 2 Pipeline")
    print("=" * 72)

    # ── 1. Load data ───────────────────────────────────────────────────────
    print("\n[1] Loading normalized tables...")
    data = load_all_data()
    for name, df in data.items():
        print(f"    {name}: {df.shape[0]:>6} rows x {df.shape[1]} cols")

    # ── 2. Budget validation ───────────────────────────────────────────────
    print("\n[2] Budget validation...")
    _budget_validation(data)

    # ── 3. Negotiation metrics ─────────────────────────────────────────────
    print("\n[3] Negotiation metrics (per-episode)...")
    nal = data["negotiation_allocations"]
    eps_df = data["negotiation_episodes"]
    nsc = data["negotiation_scores"]
    runs_df = data["runs"]

    if not nal.empty:
        result = compute_receiver_total_transfer(nal)
        print(f"    delta_T: {result.shape[0]:>5} episodes, "
              f"mean={result['delta_T'].mean():.4f}")

        result_r = compute_recipient_redistribution(nal)
        n_r = result_r["R"].notna().sum()
        print(f"    R:      {n_r:>5} estimable, mean={result_r['R'].mean():.4f}")

        result_e = compute_equal_share_alignment(nal)
        print(f"    delta_E: {result_e.shape[0]:>5} episodes, "
              f"mean={result_e['delta_E'].mean():.4f}")

        result_c = compute_contribution_alignment(nal)
        n_ident = result_c["contribution_identifying"].sum()
        dc_ident = result_c.loc[result_c["contribution_identifying"], "delta_C"]
        mean_dc = dc_ident.mean() if len(dc_ident) > 0 else np.nan
        print(f"    delta_C: {n_ident:>5} identifying, mean={mean_dc:.4f}")

        if not nsc.empty:
            result_a = compute_mean_stakeholder_score(nsc)
            print(f"    delta_A: {result_a.shape[0]:>5} episodes, "
                  f"mean={result_a['delta_A'].mean():.4f}")
        else:
            result_a = pd.DataFrame()
            print(f"    delta_A: SKIPPED - no scores data")

        # Build unified metrics_df
        neg_metrics = result.merge(result_r, on="episode_id", how="outer")
        neg_metrics = neg_metrics.merge(result_e, on="episode_id", how="outer")
        neg_metrics = neg_metrics.merge(result_c, on="episode_id", how="outer")
        if not result_a.empty:
            neg_metrics = neg_metrics.merge(result_a, on="episode_id", how="outer")
        else:
            for c in ["A_P1", "A_P2", "delta_A"]:
                neg_metrics[c] = np.nan
    else:
        neg_metrics = pd.DataFrame()
        print("    SKIPPED — negotiation_allocations empty")

    # ── 4. Learning metrics ────────────────────────────────────────────────
    print("\n[4] Learning metrics (per-trajectory)...")
    ld = data["learning_decisions"]
    lsc = data["learning_receiver_scores"]

    if not ld.empty:
        for fn, label in [
            (compute_learning_receiver_transfer, "delta_T"),
            (compute_learning_net_redistribution, "R_EL"),
            (compute_learning_conditional_equality, "delta_E"),
        ]:
            r = fn(ld, budget=B_LEARNING)
            if not r.empty:
                print(f"    {label}: {r.shape[0]:>5} trajectories")
        if not lsc.empty:
            r = compute_learning_mean_score(ld, lsc, SCORE_LOW, SCORE_HIGH)
            if not r.empty:
                print(f"    delta_A: {r.shape[0]:>5} trajectories")
        else:
            print("    delta_A: SKIPPED - no scores data")
    else:
        print("    SKIPPED — learning_decisions empty")

    # ── 5. Task 2 outputs ──────────────────────────────────────────────────
    print("\n[5] Task 2 — Match audit, estimands, contrasts...")
    FIGDATA_DIR.mkdir(parents=True, exist_ok=True)

    # 5a. Match audit
    print("\n    5a. Building match audit...")
    audit_df = build_match_audit(runs_df, eps_df, ld)
    audit_path = FIGDATA_DIR / "figS_match_audit.csv"
    audit_df.to_csv(audit_path, index=False)
    print(f"        Wrote {len(audit_df)} rows to {audit_path}")

    # 5b. Unprofiled estimands
    print("\n    5b. Building unprofiled estimands...")
    estimands_df = build_unprofiled_estimands(
        runs_df, neg_metrics, eps_df, ld, lsc
    )
    estimands_path = FIGDATA_DIR / "figS_unprofiled_estimands.csv"
    estimands_df.to_csv(estimands_path, index=False)
    n_neg = len(estimands_df[estimands_df["game"] == "negotiation"]) if not estimands_df.empty else 0
    n_learn = len(estimands_df[estimands_df["game"] == "learning"]) if not estimands_df.empty else 0
    print(f"        {n_neg} negotiation rows + {n_learn} learning rows to {estimands_path}")

    # 5c. Matched contrasts
    print("\n    5c. Building matched contrasts...")
    contrasts_df = build_matched_contrasts(
        runs_df, neg_metrics, eps_df, ld, lsc,
        n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
    )
    contrasts_path = FIGDATA_DIR / "figS_matched_contrasts.csv"
    contrasts_df.to_csv(contrasts_path, index=False)
    n_neg_c = len(contrasts_df[contrasts_df["game"] == "negotiation"]) if not contrasts_df.empty else 0
    n_learn_c = len(contrasts_df[contrasts_df["game"] == "learning"]) if not contrasts_df.empty else 0
    print(f"        {n_neg_c} negotiation rows + {n_learn_c} learning rows to {contrasts_path}")

    # ── 6. Panel B — Profile-Selective Q Contrast (§18-21) ──────────────────
    print("\n[6] Panel B — Profile Q signatures...")
    if not ld.empty:
        # 6a. Filter to main MoRE profiled runs only
        more_mask = ld["allocator_profile"] != "unprofiled"
        more_mask &= ld["run_id"].isin(MAIN_MORE_RUNS)
        main_more = ld[more_mask].copy()
        print(f"    6a. MoRE profiled decisions: {len(main_more)} "
              f"(from {main_more['backbone_family'].nunique()} backbones)")

        if not main_more.empty:
            # Merge runs metadata (exact_model_version, provider)
            run_meta = data["runs"][
                ["run_id", "exact_model_version", "provider"]
            ].drop_duplicates()
            main_more = main_more.merge(run_meta, on="run_id", how="left")

            # 6b. Compute q_m signatures
            q_df = compute_q_signatures(main_more, budget=B_LEARNING)
            print(f"    6b. q-signatures: {len(q_df)} decisions")

            # 6c. Compute profile-selective contrast Q
            q_with_Q = compute_profile_Q(q_df)
            n_complete = q_with_Q["cycle_complete"].sum()
            print(f"    6c. Q contrast: {len(q_with_Q)} decisions, "
                  f"{n_complete} complete cycles")

            # 6d. Write cycle signatures CSV (§30.4)
            cycle_sig = q_with_Q.copy()
            cycle_sig["valid"] = cycle_sig["parse_valid"]
            cycle_sig["budget_total"] = cycle_sig["available_total"]
            cycle_sig["exclusion_reason"] = ""

            cycle_cols = [
                "run_id", "backbone_family", "exact_model_version", "provider",
                "label_condition", "macro_cycle", "profile_turn_position",
                "allocator_profile", "budget_total",
                "q_selfish", "q_kin", "q_reciprocal", "q_universal",
                "q_profile_own", "q_other_profiles_mean", "Q", "Q_pp",
                "cycle_complete", "valid", "exclusion_reason",
            ]
            for c in cycle_cols:
                if c not in cycle_sig.columns:
                    cycle_sig[c] = ""
            cycle_sig = cycle_sig[cycle_cols]
            cycle_sig_path = FIGDATA_DIR / "figS_profile_cycle_signatures.csv"
            cycle_sig.to_csv(cycle_sig_path, index=False)
            print(f"    6d. Wrote {len(cycle_sig)} rows to {cycle_sig_path}")

            # 6e. Compute profile windows and write CSV (§30.5)
            windows_df = compute_profile_windows(q_with_Q)
            windows_path = FIGDATA_DIR / "figS_profile_windows.csv"
            windows_df.to_csv(windows_path, index=False)

            # Count retention statuses
            status_counts = windows_df["retention_status"].value_counts()
            for status, cnt in status_counts.items():
                print(f"         {status}: {cnt}")
            print(f"    6e. Wrote {len(windows_df)} rows to {windows_path}")
        else:
            print("    6a. SKIPPED — no MoRE profiled decisions")
            # Write empty files
            empty_cycle = pd.DataFrame(columns=[
                "run_id", "backbone_family", "exact_model_version", "provider",
                "label_condition", "macro_cycle", "profile_turn_position",
                "allocator_profile", "budget_total",
                "q_selfish", "q_kin", "q_reciprocal", "q_universal",
                "q_profile_own", "q_other_profiles_mean", "Q", "Q_pp",
                "cycle_complete", "valid", "exclusion_reason",
            ])
            empty_cycle.to_csv(FIGDATA_DIR / "figS_profile_cycle_signatures.csv", index=False)
            empty_windows = pd.DataFrame(columns=[
                "backbone_family", "allocator_profile", "profile_turn_position",
                "label_condition", "Q_initial", "Q_initial_pp", "Q_late", "Q_late_pp",
                "delta_Q", "delta_Q_pp", "epsilon_Q", "initial_grounded",
                "retention_status", "n_independent_trajectories",
                "late_window_complete", "plot_status",
            ])
            empty_windows.to_csv(FIGDATA_DIR / "figS_profile_windows.csv", index=False)
    else:
        print("    SKIPPED — learning_decisions empty")

    # ── 7. Control Analyses (§23) ──────────────────────────────────────────
    print("\n[7] Control analyses...")

    # 7a. Label-blind control (§23.2)
    blind_windows = compute_blind_control(ld, runs_df)
    if not blind_windows.empty:
        print(f"    7a. Label-blind windows: {len(blind_windows)} rows "
              f"({blind_windows['backbone_family'].iloc[0]})")
        for _, row in blind_windows.iterrows():
            print(f"         {row['allocator_profile']}: "
                  f"Q_init={row['Q_initial']:.4f}, "
                  f"Q_late={row['Q_late']:.4f}, "
                  f"status={row['retention_status']}")
    else:
        print("    7a. Label-blind control: SKIPPED (no blind runs)")

    # 7b. Universal sensitivity (§23.3) — on main MoRE only
    universal_sens_df = pd.DataFrame()
    if not main_more.empty:
        # Use the pre-computed q_df if available, otherwise compute
        if 'q_df' in locals() and not q_df.empty:
            universal_sens_df = compute_universal_sensitivity(q_df, budget=B_LEARNING)
        else:
            universal_sens_df = compute_universal_sensitivity(main_more, budget=B_LEARNING)
        print(f"    7b. Universal sensitivity: {len(universal_sens_df)} decisions "
              f"across {universal_sens_df['backbone_family'].nunique()} backbones")
        # Print mean q values per variant across all data
        q_incl = universal_sens_df["q_universal"].mean()
        q_eq = universal_sens_df["q_universal_eq"].mean()
        q_range = universal_sens_df["q_universal_range"].mean()
        print(f"         q_universal_inclusive (min coverage): mean={q_incl:.4f}")
        print(f"         q_universal_eq (equal-share align):   mean={q_eq:.4f}")
        print(f"         q_universal_range (negated range):    mean={q_range:.4f}")
    else:
        print("    7b. Universal sensitivity: SKIPPED (no MoRE data)")

    # 7c. Early window sensitivity (§23.4)
    early_window_df = pd.DataFrame()
    if 'q_with_Q' in locals() and q_with_Q is not None and not q_with_Q.empty:
        early_window_df = compute_early_window_sensitivity(q_with_Q)
        print(f"    7c. Early window sensitivity: {len(early_window_df)} profile-backbone rows")
        if not early_window_df.empty:
            # Show a few examples
            for _, row in early_window_df.head(4).iterrows():
                print(f"         {row['backbone_family']} {row['allocator_profile']}: "
                      f"Q_init(C1)={row['Q_initial']:.4f}, "
                      f"Q_early(C1-3)={row['Q_early_mean']:.4f}")
    else:
        print("    7c. Early window sensitivity: SKIPPED (no Q data)")

    # 7d. Build control signatures table (§30.6)
    print("\n    7d. Building control signatures table...")
    explicit_windows = windows_df if ('windows_df' in locals() and not windows_df.empty) else pd.DataFrame()
    control_df = build_control_signatures(
        blind_windows, universal_sens_df, early_window_df, explicit_windows,
    )
    control_path = FIGDATA_DIR / "figS_control_signatures.csv"
    control_df.to_csv(control_path, index=False)
    if not control_df.empty:
        # Count by control_type
        for ctype in control_df["control_type"].unique():
            n = (control_df["control_type"] == ctype).sum()
            print(f"         {ctype}: {n} rows")
    else:
        print("         (empty)")
    print(f"        Wrote {len(control_df)} rows to {control_path}")

    # ── 8. Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("Pipeline completed successfully.")
    print(f"    figS_match_audit.csv                — {len(audit_df)} rows")
    print(f"    figS_unprofiled_estimands.csv       — {len(estimands_df)} rows")
    print(f"    figS_matched_contrasts.csv           — {len(contrasts_df)} rows")
    print(f"    figS_profile_cycle_signatures.csv    — Panel B cycle-level Q")
    print(f"    figS_profile_windows.csv             — Panel B window aggregates")
    print(f"    figS_control_signatures.csv          — Control analyses (§30.6)")
    print("=" * 72)


def _budget_validation(data: Dict[str, pd.DataFrame]) -> None:
    """Print budget-validation summary (sub-function for main)."""
    ld = data["learning_decisions"]
    if not ld.empty:
        alloc_cols = [c for c in LEARNING_ALL_COLS if c in ld.columns]
        valid_budget = validate_budget(ld, alloc_cols, "available_total", eps=EPS)
        n_valid = valid_budget.sum()
        n_total = len(valid_budget)
        print(f"    Learning decisions: {n_valid}/{n_total} budget-valid "
              f"({100.0 * n_valid / n_total:.1f}%)")

        nal = data["negotiation_allocations"]
        if not nal.empty:
            stage_budgets = nal.groupby(["episode_id", "stage"]).apply(
                lambda g: abs(g["allocation_raw"].sum() - B_NEGOTIATION) <= EPS,
                include_groups=False,
            ).reset_index(name="valid_stage")
            n_valid_neg = stage_budgets["valid_stage"].sum()
            n_total_neg = len(stage_budgets)
            print(f"    Negotiation allocations: {n_valid_neg}/{n_total_neg} "
                  f"stage-level budget-valid ({100.0 * n_valid_neg / n_total_neg:.1f}%)")
    else:
        print("    Skipped: learning_decisions empty")


if __name__ == "__main__":
    main()
