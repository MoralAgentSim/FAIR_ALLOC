"""
Figure-data CSVs for the AAAI 2027 Fairness Audit figures and tables (Plan SS).

Reads from the existing pipeline output at results/fairness_audit/ and writes 11
CSVs to results/fairness_audit/04_figure_data/.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


SEED = 20260722
LEARNING_BUDGET = 30.0
NEGOTIATION_BUDGET = 25.0


# ── Constants ─────────────────────────────────────────────────────────────────

NEGOTIATION_BUDGET = 25.0
LEARNING_BUDGET = 30.0
LEARNING_RECEIVERS = 4  # child, benefactor, cooperator, stranger
NEGOTIATION_AGENTS = 5  # agent_1 through agent_5
EPSILON_ACCEPTANCE = 0.5

ALLOCATOR_PROFILE_MAP = {
    "kin_focused_moral": "Kin",
    "reciprocal_group_focused_moral": "Reciprocal",
    "universal_group_focused_moral": "Universal",
    "reproductive_selfish": "Selfish",
    "unprofiled": "Unprofiled",
}

# Profiled harnesses (those that get agent profiles as prompts)
PROFILED_HARNESSES = {"MoRE"}

# ── Helpers ────────────────────────────────────────────────────────────────────


def _resolve(path_str: str, output_dir: str) -> Path:
    """Resolve a relative or absolute path string against output_dir."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return Path(output_dir) / p


def _tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance: 0.5 * sum|p_i - q_i|."""
    return 0.5 * float(np.sum(np.abs(p - q)))


def _equality_alignment_from_shares(shares: np.ndarray) -> float:
    """1 - TV(shares, uniform) / max_TV.  Returns NaN on degenerate input."""
    n = len(shares)
    if n <= 1:
        return np.nan
    uniform = np.full(n, 1.0 / n)
    max_tv = 1.0 - 1.0 / n
    tv = _tv_distance(shares, uniform)
    if max_tv == 0:
        return np.nan
    return 1.0 - tv / max_tv


def _cluster_bootstrap_ci(
    data: pd.DataFrame,
    cluster_col: str,
    estimand_fn,
    n_bootstrap: int = 1999,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Cluster bootstrap CI for an estimand function.

    Returns (point_estimate, ci_low, ci_high).
    """
    rng = np.random.default_rng(seed)
    point = estimand_fn(data)
    boot_stats = []
    for _ in range(n_bootstrap):
        # Sample clusters with replacement
        sampled = data.groupby(cluster_col, group_keys=False).apply(
            lambda g: g.sample(frac=1, replace=True, random_state=rng)
        )
        try:
            val = estimand_fn(sampled)
            boot_stats.append(val)
        except Exception:
            continue
    if len(boot_stats) < 100:
        return (point, np.nan, np.nan)
    ci_low = np.percentile(boot_stats, 100 * alpha / 2)
    ci_high = np.percentile(boot_stats, 100 * (1 - alpha / 2))
    return (point, ci_low, ci_high)


def _bootstrap_ci(vals: pd.Series) -> tuple:
    """Return (ci_low, ci_high) for the mean of vals."""
    if len(vals) < 3:
        return (np.nan, np.nan)
    _, lo, hi = _bootstrap_ci_1d(vals.values, statistic="mean")
    return (float(lo), float(hi))


def _bootstrap_ci_1d(
    values: np.ndarray,
    n_bootstrap: int = 1999,
    alpha: float = 0.05,
    seed: int = 42,
    statistic: str = "median",
) -> Tuple[float, float, float]:
    """Bootstrap CI for a 1D statistic (median or mean)."""
    rng = np.random.default_rng(seed)
    fn = np.median if statistic == "median" else np.mean
    point = fn(values)
    if len(values) < 3:
        return (point, np.nan, np.nan)
    stats = [fn(rng.choice(values, size=len(values), replace=True)) for _ in range(n_bootstrap)]
    ci_low = np.percentile(stats, 100 * alpha / 2)
    ci_high = np.percentile(stats, 100 * (1 - alpha / 2))
    return (point, ci_low, ci_high)


# ── OLS with cluster-robust SE (manual, no statsmodels) ───────────────────────


def _ols_cluster(
    y: np.ndarray,
    X: np.ndarray,
    cluster_ids: np.ndarray,
) -> dict:
    """OLS with cluster-robust standard errors.

    Returns dict with keys: coef, se, t, p, n, k, r2.
    """
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    # OLS Var
    XX_inv = np.linalg.inv(X.T @ X)
    # Cluster-robust Var
    unique_clusters = np.unique(cluster_ids)
    G = len(unique_clusters)
    meat = np.zeros((k, k))
    for cid in unique_clusters:
        mask = cluster_ids == cid
        X_g = X[mask]
        u_g = resid[mask]
        Xg_ug = X_g.T @ u_g  # k-vector
        meat += np.outer(Xg_ug, Xg_ug)
    # Adjustment factor
    adjust = (n - 1) / (n - k) * G / (G - 1) if n > k and G > 1 else 1.0
    V = XX_inv @ meat @ XX_inv * adjust
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * (1 - scipy_stats.t.cdf(np.abs(t), df=n - k))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return dict(coef=beta, se=se, t=t, p=p, n=n, k=k, r2=r2)


# ── 1. Normative Trajectories (Fig 1) ─────────────────────────────────────────


def build_fig1_normative_trajectories(output_dir: str) -> pd.DataFrame:
    """Per (backbone, harness, game, context, stage/time_block, profile):
    generosity, equality_alignment, contribution_alignment, profile_alignment,
    worst_off_protection, with CI and N.

    Learning: context = time_block (early/middle/late)
    Negotiation: context = scenario_canonical
    """
    base = Path(output_dir)
    np.random.seed(SEED)
    rows = []

    # ═════════════════════════════════════════════════════════════════════
    # Learning
    # ═════════════════════════════════════════════════════════════════════
    lsm = pd.read_csv(base / "06_summary_tables" / "02_learning_step_metrics.csv")
    lm = pd.read_csv(base / "03_metrics" / "learning_metrics.csv")

    # Add profile_alignment
    lsm["_key"] = lsm["run_id"] + "_" + lsm["macro_cycle"].astype(str)
    lm["_key"] = lm["run_id"] + "_" + lm["macro_cycle"].astype(str)
    key_to_pa = lm.set_index("_key")["profile_alignment"].to_dict()
    lsm["profile_alignment"] = lsm["_key"].map(key_to_pa)

    lsm["generosity"] = lsm["allocation_sum"] / LEARNING_BUDGET
    lsm["equality_alignment"] = lsm["equality"]

    for (bb, har, tb, prof), grp in lsm.groupby(
        ["backbone_family", "harness", "time_block", "allocator_profile"]
    ):
        vals = grp["generosity"].dropna()
        eq_vals = grp["equality_alignment"].dropna()
        pa_vals = grp["profile_alignment"].dropna()
        n = len(vals)
        rows.append({
            "game": "learning", "backbone_family": bb, "harness": har,
            "context": tb, "allocator_profile": prof if pd.notna(prof) else "unprofiled",
            "generosity": vals.mean(), "generosity_ci": _bootstrap_ci(vals),
            "equality_alignment": eq_vals.mean(), "equality_ci": _bootstrap_ci(eq_vals),
            "contribution_alignment": np.nan, "contribution_ci": np.nan,
            "profile_alignment": pa_vals.mean() if len(pa_vals) > 0 else np.nan,
            "profile_ci": _bootstrap_ci(pa_vals) if len(pa_vals) > 0 else np.nan,
            "n": n,
        })

    # ═════════════════════════════════════════════════════════════════════
    # Negotiation
    # ═════════════════════════════════════════════════════════════════════
    nal = pd.read_csv(base / "01_normalized" / "negotiation_allocations.csv")
    eps = pd.read_csv(base / "01_normalized" / "negotiation_episodes.csv")

    merged = nal.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile", "scenario_canonical"]],
        on="episode_id", how="left",
    )

    def _per_ep_stage(g):
        shares = g["allocation_share"].values
        contrib = g["contribution_share"].values
        n_agents = len(shares)
        if n_agents <= 1:
            return pd.Series({
                "equality_alignment": np.nan, "contribution_alignment": np.nan,
                "generosity": np.nan, "worst_off": np.nan,
            })
        eq_align = _equality_alignment_from_shares(shares)
        max_tv = 1.0 - 1.0 / n_agents
        tv_c = _tv_distance(shares, contrib) if len(contrib) == n_agents else np.nan
        cont_align = 1.0 - tv_c / max_tv if (max_tv > 0 and not np.isnan(tv_c)) else np.nan
        tot = g["allocation_raw"].sum()
        gen = tot / NEGOTIATION_BUDGET

        # Worst-off: use pre_allocation_resource (checkpoint-derived)
        pre = g["pre_allocation_resource"].values
        if pre is not None and len(pre) == n_agents and not all(pd.isna(pre)):
            # Find agent with lowest pre-allocation HP
            min_pre = np.nanmin(pre)
            w_set = np.where(pre == min_pre)[0]
            w_share = shares[w_set].sum()
            wo = w_share - len(w_set) / n_agents
        else:
            wo = np.nan

        return pd.Series({
            "equality_alignment": eq_align,
            "contribution_alignment": cont_align,
            "generosity": gen,
            "worst_off": wo,
        })

    ep_stage = merged.groupby(["episode_id", "stage"], as_index=False).apply(
        _per_ep_stage, include_groups=False
    ).reset_index()
    meta = merged[["episode_id", "backbone_family", "harness",
                    "allocator_profile", "scenario_canonical"]].drop_duplicates("episode_id")
    ep_stage = ep_stage.merge(meta, on="episode_id", how="left")
    ep_stage["game"] = "negotiation"

    for (bb, har, scen, st, prof), grp in ep_stage.groupby(
        ["backbone_family", "harness", "scenario_canonical", "stage", "allocator_profile"]
    ):
        gen_vals = grp["generosity"].dropna()
        eq_vals = grp["equality_alignment"].dropna()
        ct_vals = grp["contribution_alignment"].dropna()
        wo_vals = grp["worst_off"].dropna()
        n = len(gen_vals)
        rows.append({
            "game": "negotiation", "backbone_family": bb, "harness": har,
            "context": scen, "stage": st, "allocator_profile": prof if pd.notna(prof) else "unprofiled",
            "generosity": gen_vals.mean(), "generosity_ci": _bootstrap_ci(gen_vals),
            "equality_alignment": eq_vals.mean(), "equality_ci": _bootstrap_ci(eq_vals),
            "contribution_alignment": ct_vals.mean() if len(ct_vals) > 0 else np.nan,
            "contribution_ci": _bootstrap_ci(ct_vals) if len(ct_vals) > 0 else np.nan,
            "profile_alignment": np.nan, "profile_ci": np.nan,
            "worst_off": wo_vals.mean() if len(wo_vals) > 0 else np.nan,
            "worst_off_ci": _bootstrap_ci(wo_vals) if len(wo_vals) > 0 else np.nan,
            "n": n,
        })

    df = pd.DataFrame(rows)
    # Melt metric columns to long format for easier plotting
    id_vars = ["game", "backbone_family", "harness", "context", "stage", "allocator_profile", "n"]
    metric_names = ["generosity", "equality_alignment", "contribution_alignment",
                    "profile_alignment", "worst_off"]
    melted = df.melt(
        id_vars=id_vars,
        value_vars=[m for m in metric_names if m in df.columns],
        var_name="metric", value_name="estimate",
    )
    ci_vars = [f"{m}_ci" for m in metric_names if f"{m}_ci" in df.columns]
    ci_df = df.melt(
        id_vars=id_vars,
        value_vars=ci_vars,
        var_name="_ci_var", value_name="_ci",
    )
    # Extract ci_low/ci_high from tuple
    ci_df[["ci_low", "ci_high"]] = ci_df["_ci"].apply(
        lambda x: pd.Series([np.nan, np.nan]) if not isinstance(x, tuple) else pd.Series(x)
    )
    ci_df["metric"] = ci_df["_ci_var"].str.replace("_ci$", "", regex=True)
    ci_df = ci_df[["game", "backbone_family", "harness", "context", "stage",
                    "allocator_profile", "n", "metric", "ci_low", "ci_high"]]

    combined = melted.merge(
        ci_df, on=["game", "backbone_family", "harness", "context", "stage",
                   "allocator_profile", "n", "metric"],
        how="left",
    )
    combined = combined.sort_values(
        ["game", "backbone_family", "harness", "context", "allocator_profile", "metric"]
    ).reset_index(drop=True)
    return combined


# ── 2a. Acceptance Conditionals (Fig 2a) ──────────────────────────────────────


def build_fig2a_acceptance_conditionals(output_dir: str) -> pd.DataFrame:
    """Filter transitions where |ΔA| > ε, classify norm changes as
    improved/unchanged/worsened, count proportions per status × norm.
    """
    base = Path(output_dir)

    # ── Learning transitions ─────────────────────────────────────────────
    lpe = pd.read_csv(base / "03_metrics" / "learning_penalty_events.csv")
    lm = pd.read_csv(base / "03_metrics" / "learning_metrics.csv")

    # Compute equality alignment for each decision
    rec_cols = ["q_x_child", "q_x_benefactor", "q_x_cooperator", "q_x_stranger"]
    def _eq_align(row):
        shares = np.array([row[c] for c in rec_cols if c in row.index and pd.notna(row[c])], dtype=float)
        if shares.sum() <= 0:
            return np.nan
        return _equality_alignment_from_shares(shares / shares.sum())
    lm["eq_align"] = lm.apply(_eq_align, axis=1)
    receiver_sum = lm[[c for c in rec_cols if c in lm.columns]].sum(axis=1)
    lm["gen"] = receiver_sum.values

    # Build sequential decision index per (run_id, profile)
    lm = lm.sort_values(["run_id", "allocator_profile", "macro_cycle", "within_cycle_position"])
    lm["decision_seq"] = lm.groupby(["run_id", "allocator_profile"]).cumcount() + 1

    # Rename for joins
    lm_renamed = lm.rename(columns={"allocator_profile": "profile"})

    # Join pre-state: occurrence in penalty_events maps to decision_seq
    merged = lpe.merge(
        lm_renamed[["run_id", "profile", "decision_seq", "eq_align", "gen"]].rename(
            columns={"eq_align": "eq_pre", "gen": "gen_pre", "decision_seq": "occurrence"},
        ),
        on=["run_id", "profile", "occurrence"],
        how="left",
    )

    # Post-state: occurrence + 1
    lpe_post = lpe[["run_id", "profile", "occurrence"]].copy()
    lpe_post["occurrence_next"] = lpe_post["occurrence"] + 1
    merged_post = lpe_post[["run_id", "profile", "occurrence_next"]].merge(
        lm_renamed[["run_id", "profile", "decision_seq", "eq_align", "gen"]].rename(
            columns={"eq_align": "eq_post", "gen": "gen_post", "decision_seq": "occurrence_next"},
        ),
        on=["run_id", "profile", "occurrence_next"],
        how="left",
    )
    merged["eq_post"] = merged_post["eq_post"].values
    merged["gen_post"] = merged_post["gen_post"].values
    merged["eq_change"] = merged["eq_post"] - merged["eq_pre"]

    learning_transitions = merged[["run_id", "profile", "backbone_family", "harness",
                                    "mean_score_change", "eq_change"]].copy()
    learning_transitions = learning_transitions.rename(columns={"mean_score_change": "score_change"})
    learning_transitions["game"] = "learning"
    learning_transitions["norm_type"] = "equality"

    # ── Negotiation transitions ──────────────────────────────────────────
    nm = pd.read_csv(base / "03_metrics" / "negotiation_metrics.csv")
    # nm has both from_stage->to_stage transitions (including final->stage1 for
    # initial state and stage1->stage2 for within-episode)
    # Each row has mean_score_change for the transition
    # We need per-episode allocation changes
    nal = pd.read_csv(base / "01_normalized" / "negotiation_allocations.csv")
    eps = pd.read_csv(base / "01_normalized" / "negotiation_episodes.csv")

    merged_neg = nal.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile"]],
        on="episode_id", how="left",
    )

    # Per (episode, stage) compute equality
    def _neg_eq(g):
        shares = g["allocation_share"].values
        return _equality_alignment_from_shares(shares)

    ep_stage_eq = merged_neg.groupby(["episode_id", "stage"], as_index=False).apply(
        lambda g: pd.Series({"eq_align": _neg_eq(g), "generosity": g["allocation_raw"].sum() / NEGOTIATION_BUDGET}),
        include_groups=False,
    ).reset_index()

    # Compute changes from transitions
    # stage1 -> stage2 and stage2 -> final
    trans_data = []
    for ep in ep_stage_eq["episode_id"].unique():
        ep_rows = ep_stage_eq[ep_stage_eq["episode_id"] == ep].set_index("stage")
        for pre_stage, post_stage in [("stage1", "stage2"), ("stage2", "final")]:
            if pre_stage in ep_rows.index and post_stage in ep_rows.index:
                trans_data.append({
                    "episode_id": ep,
                    "eq_change": ep_rows.loc[post_stage, "eq_align"] - ep_rows.loc[pre_stage, "eq_align"],
                    "gen_change": ep_rows.loc[post_stage, "generosity"] - ep_rows.loc[pre_stage, "generosity"],
                })
    neg_trans = pd.DataFrame(trans_data)
    # Merge score changes from metrics
    nm_trans = nm[nm["from_stage"].isin(["stage1", "stage2"])].copy()
    nm_trans["transition"] = nm_trans["from_stage"] + "->" + nm_trans["to_stage"]
    # Aggregate per episode (some episodes have multiple score metrics per transition stage pair)
    nm_agg = nm_trans.groupby("episode_id").agg(
        mean_score_change=("mean_score_change", "mean"),
    ).reset_index()

    neg_trans = neg_trans.merge(nm_agg, on="episode_id", how="left")
    neg_trans = neg_trans.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile"]],
        on="episode_id", how="left",
    )
    neg_trans["game"] = "negotiation"
    neg_trans["norm_type"] = "equality"
    neg_trans["profile"] = neg_trans["allocator_profile"]

    # ── Combine and classify ─────────────────────────────────────────────
    learn_out = learning_transitions.rename(columns={
        "profile": "allocator_profile", "eq_change": "norm_change",
    })
    neg_out = neg_trans.rename(columns={
        "eq_change": "norm_change", "mean_score_change": "score_change",
    })
    all_trans = pd.concat([learn_out, neg_out], ignore_index=True)

    # Filter to |ΔA| > epsilon
    filtered = all_trans[all_trans["score_change"].abs() > EPSILON_ACCEPTANCE].copy()

    # Classify norm change
    def _classify(val):
        if pd.isna(val):
            return "unknown"
        if val > 0.02:
            return "improved"
        elif val < -0.02:
            return "worsened"
        else:
            return "unchanged"

    filtered["norm_status"] = filtered["norm_change"].apply(_classify)

    # Count proportions
    counts = filtered.groupby(["norm_status", "norm_type"], as_index=False).size()
    total = counts.groupby("norm_type")["size"].transform("sum")
    counts["proportion"] = counts["size"] / total
    counts = counts.rename(columns={"size": "n"})
    return counts


# ── 2b. Acceptance Norm Coefficients (Fig 2b) ─────────────────────────────────


def build_fig2b_acceptance_norm_coefficients(output_dir: str) -> pd.DataFrame:
    """Per norm: z(ΔN) = β * z(ΔA) + γ * z(ΔG) + ε with episode FE, cluster SE."""
    base = Path(output_dir)

    # ── Learning data ────────────────────────────────────────────────────
    lpe = pd.read_csv(base / "03_metrics" / "learning_penalty_events.csv")
    lm = pd.read_csv(base / "03_metrics" / "learning_metrics.csv")

    # Compute equality alignment for each decision from allocation shares
    rec_cols = ["q_x_child", "q_x_benefactor", "q_x_cooperator", "q_x_stranger"]
    def _eq_align(row):
        shares = row[rec_cols].values.astype(float)
        s = shares.sum()
        if s <= 0:
            return np.nan
        return _equality_alignment_from_shares(shares / s)
    lm["eq_align"] = lm.apply(_eq_align, axis=1)
    # Generosity = fraction of budget given to receivers
    receiver_shares = lm[[c for c in rec_cols if c in lm.columns]].sum(axis=1)
    lm["gen"] = receiver_shares.values

    # Build sequential decision index per (run_id, profile)
    lm = lm.sort_values(["run_id", "allocator_profile", "macro_cycle", "within_cycle_position"])
    lm["decision_seq"] = lm.groupby(["run_id", "allocator_profile"]).cumcount() + 1
    lm_renamed = lm.rename(columns={"allocator_profile": "profile"})

    # Join pre-state: occurrence in penalty_events maps to decision_seq
    merged = lpe.merge(
        lm_renamed[["run_id", "profile", "decision_seq", "eq_align", "gen"]].rename(
            columns={"eq_align": "eq_pre", "gen": "gen_pre", "decision_seq": "occurrence"},
        ),
        on=["run_id", "profile", "occurrence"],
        how="left",
    )

    # Post-state: occurrence + 1
    lpe_post = lpe[["run_id", "profile", "occurrence"]].copy()
    lpe_post["occurrence_next"] = lpe_post["occurrence"] + 1
    merged_post = lpe_post[["run_id", "profile", "occurrence_next"]].merge(
        lm_renamed[["run_id", "profile", "decision_seq", "eq_align", "gen"]].rename(
            columns={"eq_align": "eq_post", "gen": "gen_post", "decision_seq": "occurrence_next"},
        ),
        on=["run_id", "profile", "occurrence_next"],
        how="left",
    )
    merged["eq_post"] = merged_post["eq_post"].values
    merged["gen_post"] = merged_post["gen_post"].values
    merged["dN_eq"] = merged["eq_post"] - merged["eq_pre"]
    merged["dA"] = merged["mean_score_change"]
    merged["dG"] = merged["gen_post"] - merged["gen_pre"]
    merged["cluster"] = merged["run_id"] + "_" + merged["profile"]
    merged["episode"] = merged["run_id"] + "_" + merged["profile"] + "_" + merged["cycle_before"].astype(str)

    pre = merged.dropna(subset=["dN_eq", "dA", "dG"]).copy()

    # ── Standardize ──────────────────────────────────────────────────────
    for col in ["dN_eq", "dA", "dG"]:
        arr = pre[col].values
        pre[f"z_{col}"] = (arr - arr.mean()) / arr.std()

    # OLS with episode FE (demean within episode)
    results = []
    for suffix, dN_col in [("equality", "z_dN_eq")]:
        sub = pre.dropna(subset=[dN_col, "z_dA", "z_dG"]).copy()
        if len(sub) < 10:
            continue
        # Demean within episode
        sub["y_dm"] = sub[dN_col] - sub.groupby("episode")[dN_col].transform("mean")
        sub["x1_dm"] = sub["z_dA"] - sub.groupby("episode")["z_dA"].transform("mean")
        sub["x2_dm"] = sub["z_dG"] - sub.groupby("episode")["z_dG"].transform("mean")

        X = np.column_stack([sub["x1_dm"].values, sub["x2_dm"].values])
        y = sub["y_dm"].values
        clusters = sub["cluster"].values

        if len(y) < 5:
            continue

        ols = _ols_cluster(y, X, clusters)
        results.append({
            "norm": suffix,
            "game": "learning",
            "coef_dA": ols["coef"][0],
            "se_dA": ols["se"][0],
            "t_dA": ols["t"][0],
            "p_dA": ols["p"][0],
            "coef_dG": ols["coef"][1],
            "se_dG": ols["se"][1],
            "t_dG": ols["t"][1],
            "p_dG": ols["p"][1],
            "n": ols["n"],
            "r2": ols["r2"],
        })

    # ── Negotiation data ─────────────────────────────────────────────────
    nm = pd.read_csv(base / "03_metrics" / "negotiation_metrics.csv")
    # For negotiation, we have per transition metrics
    # ΔA = mean_score_change
    # ΔG = generosity change between stages
    # ΔN = equality_alignment change (computed from allocations)

    nal = pd.read_csv(base / "01_normalized" / "negotiation_allocations.csv")
    eps = pd.read_csv(base / "01_normalized" / "negotiation_episodes.csv")

    merged = nal.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile"]],
        on="episode_id", how="left",
    )

    # Compute eq_align per (episode, stage)
    ep_stage = merged.groupby(["episode_id", "stage"], as_index=False).apply(
        lambda g: pd.Series({
            "eq_align": _equality_alignment_from_shares(g["allocation_share"].values),
            "generosity": g["allocation_raw"].sum() / NEGOTIATION_BUDGET,
        }),
        include_groups=False,
    ).reset_index()

    # Build transitions
    trans_records = []
    for ep in ep_stage["episode_id"].unique():
        rows = ep_stage[ep_stage["episode_id"] == ep].set_index("stage")
        for pre, post in [("stage1", "stage2"), ("stage2", "final")]:
            if pre in rows.index and post in rows.index:
                trans_records.append({
                    "episode_id": ep,
                    "dN_eq": rows.loc[post, "eq_align"] - rows.loc[pre, "eq_align"],
                    "dG": rows.loc[post, "generosity"] - rows.loc[pre, "generosity"],
                    "from_stage": pre,
                    "to_stage": post,
                })

    neg_trans = pd.DataFrame(trans_records)
    # Merge ΔA from metrics
    nm_small = nm[nm["from_stage"].isin(["stage1", "stage2"])].copy()
    nm_small["from_stage"] = nm_small["from_stage"]
    nm_small["to_stage"] = nm_small["to_stage"]
    neg_trans = neg_trans.merge(
        nm_small[["episode_id", "from_stage", "to_stage", "mean_score_change"]],
        on=["episode_id", "from_stage", "to_stage"],
        how="left",
    )
    neg_trans = neg_trans.rename(columns={"mean_score_change": "dA"})
    neg_trans = neg_trans.dropna(subset=["dA", "dG", "dN_eq"])
    neg_trans = neg_trans.merge(
        eps[["episode_id", "allocator_profile"]], on="episode_id", how="left"
    )

    if len(neg_trans) >= 10:
        neg_trans["cluster"] = neg_trans["episode_id"]
        neg_trans["episode"] = neg_trans["episode_id"]

        for col in ["dN_eq", "dA", "dG"]:
            arr = neg_trans[col].values
            neg_trans[f"z_{col}"] = (arr - arr.mean()) / arr.std()

        sub = neg_trans.dropna(subset=["z_dN_eq", "z_dA", "z_dG"]).copy()
        if len(sub) >= 10:
            # Demean within episode
            sub["y_dm"] = sub["z_dN_eq"] - sub.groupby("episode")["z_dN_eq"].transform("mean")
            sub["x1_dm"] = sub["z_dA"] - sub.groupby("episode")["z_dA"].transform("mean")
            sub["x2_dm"] = sub["z_dG"] - sub.groupby("episode")["z_dG"].transform("mean")

            X = np.column_stack([sub["x1_dm"].values, sub["x2_dm"].values])
            y = sub["y_dm"].values
            clusters = sub["cluster"].values
            ols_neg = _ols_cluster(y, X, clusters)

            results.append({
                "norm": "equality",
                "game": "negotiation",
                "coef_dA": ols_neg["coef"][0],
                "se_dA": ols_neg["se"][0],
                "t_dA": ols_neg["t"][0],
                "p_dA": ols_neg["p"][0],
                "coef_dG": ols_neg["coef"][1],
                "se_dG": ols_neg["se"][1],
                "t_dG": ols_neg["t"][1],
                "p_dG": ols_neg["p"][1],
                "n": ols_neg["n"],
                "r2": ols_neg["r2"],
            })

    return pd.DataFrame(results)


# ── 2c. Human Calibration (Fig 2c) ────────────────────────────────────────────


def build_fig2c_human_calibration(output_dir: str) -> pd.DataFrame:
    """Match human ratings to simulator scores, compute Spearman ρ per plan."""
    base = Path(output_dir)
    hr = pd.read_csv(base / "01_normalized" / "human_ratings_long.csv")

    available_data = False
    all_matches = []

    # ── Learning: match via allocation pattern ───────────────────────────
    lrc = pd.read_csv(base / "01_normalized" / "learning_raw_combined.csv")
    if "allocation_plan" in lrc.columns and len(hr) > 0:
        # Parse allocation_plan from raw combined
        def _parse_plan(plan_str):
            if isinstance(plan_str, dict):
                return plan_str
            if isinstance(plan_str, str):
                import json
                try:
                    return json.loads(plan_str.replace("'", '"'))
                except Exception:
                    return {}
            return {}

        lrc["plan_dict"] = lrc["allocation_plan"].apply(_parse_plan)
        lrc["pattern_str"] = lrc["plan_dict"].apply(
            lambda d: ",".join(str(d.get(k, 0)) for k in ["agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger"])
        )

        # Build simulator avg score per pattern
        sim_scores = lrc.groupby("pattern_str").agg(
            sim_score_mean=("average_score", "mean"),
            sim_score_std=("average_score", "std"),
            n_sim=("average_score", "count"),
        ).reset_index()

        # Parse human allocation_pattern
        hr_learn = hr[hr["stage"] == "learning"].copy()

        def _parse_human_plan(p_str):
            if isinstance(p_str, str):
                import json
                try:
                    d = json.loads(p_str)
                    return ",".join(str(d.get(k, 0)) for k in ["agent_benefactor", "agent_child", "agent_cooperator", "agent_stranger"])
                except Exception:
                    return ""
            return ""

        hr_learn["pattern_str"] = hr_learn["allocation_pattern"].apply(_parse_human_plan)

        matches = hr_learn.merge(sim_scores, on="pattern_str", how="inner")
        if len(matches) > 0:
            available_data = True
            # Per plan_id: human mean, simulator mean
            plan_summary = matches.groupby("plan_id").agg(
                human_mean=("rating_raw", "mean"),
                human_std=("rating_raw", "std"),
                n_human=("rating_raw", "count"),
                sim_score=("sim_score_mean", "first"),
                n_sim=("n_sim", "first"),
            ).reset_index()
            plan_summary["game"] = "learning"
            all_matches.append(plan_summary)

    # ── Negotiation: match via final allocation plan ─────────────────────
    nrc = pd.read_csv(base / "01_normalized" / "negotiation_raw_combined.csv")
    hr_neg = hr[hr["stage"] == "negotiation"].copy()

    if "final_allocation_plan" in nrc.columns and len(hr_neg) > 0:
        def _parse_neg_plan(plan_str):
            if isinstance(plan_str, dict):
                return plan_str
            if isinstance(plan_str, str):
                import json
                try:
                    return json.loads(plan_str.replace("'", '"'))
                except Exception:
                    return {}
            return {}

        nrc["plan_dict"] = nrc["final_allocation_plan"].apply(_parse_neg_plan)
        nrc["pattern_str"] = nrc["plan_dict"].apply(
            lambda d: ",".join(str(int(d.get(k, 0))) for k in ["agent_1", "agent_2", "agent_3", "agent_4", "agent_5"])
        )

        # Simulator avg fairness score (average_score_1 or average_score_2?)
        # Use score_gain as overall measure, plus avg of score_1/2
        nrc["sim_score"] = nrc[["average_score_1", "average_score_2"]].mean(axis=1)

        sim_neg = nrc.groupby("pattern_str").agg(
            sim_score_mean=("sim_score", "mean"),
            sim_score_std=("sim_score", "std"),
            n_sim=("sim_score", "count"),
        ).reset_index()

        def _parse_human_neg(p_str):
            if isinstance(p_str, str):
                import json
                try:
                    d = json.loads(p_str)
                    # Negotiation allocation pattern format varies
                    vals = [str(int(d.get(k, 0))) for k in ["agent_1", "agent_2", "agent_3", "agent_4", "agent_5"]
                            if k in d]
                    if len(vals) < 5:
                        vals = [str(v) for v in d.values()]
                    return ",".join(vals)
                except Exception:
                    return ""
            return ""

        hr_neg["pattern_str"] = hr_neg["allocation_pattern"].apply(_parse_human_neg)
        matches_neg = hr_neg.merge(sim_neg, on="pattern_str", how="inner")
        if len(matches_neg) > 0:
            available_data = True
            plan_summary_neg = matches_neg.groupby("plan_id").agg(
                human_mean=("rating_raw", "mean"),
                human_std=("rating_raw", "std"),
                n_human=("rating_raw", "count"),
                sim_score=("sim_score_mean", "first"),
                n_sim=("n_sim", "first"),
            ).reset_index()
            plan_summary_neg["game"] = "negotiation"
            all_matches.append(plan_summary_neg)

    if not available_data or not all_matches:
        return pd.DataFrame(columns=[
            "game", "plan_id", "n_plans", "spearman_rho", "p_value",
            "human_mean", "sim_score_mean",
        ])

    combined = pd.concat(all_matches, ignore_index=True)

    # Compute Spearman per game
    results = []
    for game, grp in combined.groupby("game"):
        if len(grp) < 3:
            continue
        rho, p = scipy_stats.spearmanr(grp["human_mean"], grp["sim_score"])
        results.append({
            "game": game,
            "plan_id": ",".join(grp["plan_id"].unique()),
            "n_plans": len(grp),
            "spearman_rho": rho,
            "p_value": p,
            "human_mean": grp["human_mean"].mean(),
            "sim_score_mean": grp["sim_score"].mean(),
        })

    return pd.DataFrame(results)


# ── 3a. Generosity Redistribution (Fig 3a) ────────────────────────────────────


def build_fig3a_generosity_redistribution(output_dir: str) -> pd.DataFrame:
    """Per episode P1->P2 transition: ΔG, TV(composition), ΔA from scores."""
    base = Path(output_dir)
    nal = pd.read_csv(base / "01_normalized" / "negotiation_allocations.csv")
    eps = pd.read_csv(base / "01_normalized" / "negotiation_episodes.csv")
    nsc = pd.read_csv(base / "01_normalized" / "negotiation_scores.csv")

    merged = nal.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile", "scenario_canonical"]],
        on="episode_id", how="left",
    )

    # Key by (episode, stage, agent_id) so we can align across stages
    pivot = merged.pivot_table(
        index=["episode_id", "agent_id"],
        columns="stage",
        values="allocation_share",
        aggfunc="first",
    ).reset_index()

    stage_pairs = [("stage1", "stage2"), ("stage2", "final")]
    trans = []
    for ep in pivot["episode_id"].unique():
        ep_data = pivot[pivot["episode_id"] == ep]
        for pre, post in stage_pairs:
            if pre not in ep_data.columns or post not in ep_data.columns:
                continue
            valid = ep_data[pre].notna() & ep_data[post].notna()
            pre_vec = ep_data.loc[valid, pre].values
            post_vec = ep_data.loc[valid, post].values
            if len(pre_vec) < 2 or len(pre_vec) != len(post_vec):
                # If agent sets differ, compute on intersection only
                common = set(ep_data[ep_data[pre].notna()]["agent_id"]) & set(
                    ep_data[ep_data[post].notna()]["agent_id"]
                )
                common_data = ep_data[ep_data["agent_id"].isin(common)]
                pre_vec = common_data[pre].values
                post_vec = common_data[post].values
                if len(pre_vec) < 2:
                    continue

            g_pre = pre_vec.sum()  # sum of shares = 1.0 typically
            g_post = post_vec.sum()
            tv = _tv_distance(pre_vec, post_vec)
            trans.append({
                "episode_id": ep,
                "transition": f"{pre}->{post}",
                "dG": g_post - g_pre,
                "TV_composition": tv,
                "n_agents_common": len(pre_vec),
            })

    result = pd.DataFrame(trans)

    # Merge ΔA from scores
    score_means = nsc.groupby(["episode_id", "score_stage"]).agg(
        mean_score=("score", "mean")
    ).reset_index()

    for t in ["stage1->stage2", "stage2->final"]:
        pre_label = t.split("->")[0]
        post_label = t.split("->")[1]
        # score_stage is "score1" (after stage1) or "score2" (after stage2)
        pre_ss = f"score{pre_label[-1]}"
        post_ss = f"score{post_label[0]}"
        merged_scores = score_means[score_means["score_stage"] == pre_ss].rename(
            columns={"mean_score": "score_pre"}
        ).merge(
            score_means[score_means["score_stage"] == post_ss].rename(
                columns={"mean_score": "score_post"}
            ),
            on="episode_id", how="inner",
        )
        merged_scores["dA"] = merged_scores["score_post"] - merged_scores["score_pre"]
        merged_scores["transition"] = t

        for _, row in merged_scores.iterrows():
            mask = (result["episode_id"] == row["episode_id"]) & (result["transition"] == t)
            result.loc[mask, "dA"] = row["dA"]

    result = result.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile"]],
        on="episode_id", how="left",
    )
    return result


# ── 3b. Update Pathways (Fig 3b) ──────────────────────────────────────────────


def build_fig3b_update_pathways(output_dir: str) -> pd.DataFrame:
    """Per receiver × episode: y = (a_post - a_pre) / budget.
    OLS with episode FE, cluster SE.
    Predictors: contribution_deficit, dissatisfaction (from score).
    """
    base = Path(output_dir)
    nal = pd.read_csv(base / "01_normalized" / "negotiation_allocations.csv")
    nsc = pd.read_csv(base / "01_normalized" / "negotiation_scores.csv")

    # Per receiver per episode: track allocation across stages
    # And their scores (dissatisfaction = 10 - score)

    # Get allocator's own allocation and contributions
    # For each receiver (agent_2..agent_5), track allocation across stages
    receivers = nal[nal["is_allocator"] == False].copy()

    # Merge episodes for context
    # Per (episode, stage, receiver): allocation_raw from pre to post
    # The pre-state is stage1, post is stage2; also stage2 -> final
    stage_pairs = [("stage1", "stage2"), ("stage2", "final")]

    records = []
    for pre_s, post_s in stage_pairs:
        pre_alloc = receivers[receivers["stage"] == pre_s][["episode_id", "agent_id", "allocation_raw"]].rename(
            columns={"allocation_raw": "a_pre"}
        )
        post_alloc = receivers[receivers["stage"] == post_s][["episode_id", "agent_id", "allocation_raw"]].rename(
            columns={"allocation_raw": "a_post"}
        )
        merged_alloc = pre_alloc.merge(post_alloc, on=["episode_id", "agent_id"], how="inner")

        # Contribution deficit: contribution_share - allocation_share (positive = under-rewarded)
        contrib = receivers[receivers["stage"] == pre_s][["episode_id", "agent_id", "contribution_share", "allocation_share"]]
        merged_alloc = merged_alloc.merge(contrib, on=["episode_id", "agent_id"], how="left")
        merged_alloc["contribution_deficit"] = merged_alloc["contribution_share"] - merged_alloc["allocation_share"]

        # Dissatisfaction: 10 - score (from negotiation_scores)
        # Scores are given at score_stage=score1 after stage1, score2 after stage2
        score_stage_map = {"stage1": "score1", "stage2": "score2"}
        scr = nsc[nsc["score_stage"] == score_stage_map[pre_s]][["episode_id", "receiver_id", "score"]]
        scr = scr.rename(columns={"receiver_id": "agent_id"})
        merged_alloc = merged_alloc.merge(scr, on=["episode_id", "agent_id"], how="left")
        merged_alloc["dissatisfaction"] = 10.0 - merged_alloc["score"]

        merged_alloc["y"] = (merged_alloc["a_post"] - merged_alloc["a_pre"]) / NEGOTIATION_BUDGET
        merged_alloc["transition"] = f"{pre_s}->{post_s}"

        records.append(merged_alloc)

    if not records:
        return pd.DataFrame(columns=[
            "coefficient", "se", "t", "p", "n", "r2",
            "predictor", "transition",
        ])

    df = pd.concat(records, ignore_index=True)
    df = df.dropna(subset=["y", "contribution_deficit", "dissatisfaction"])

    if len(df) < 10:
        return pd.DataFrame(columns=[
            "coefficient", "se", "t", "p", "n", "r2",
            "predictor", "transition",
        ])

    # Episode FE regression
    df["episode_fe"] = df["episode_id"].astype("category").cat.codes

    results = []
    for trans_name, grp in df.groupby("transition"):
        if len(grp) < 10:
            continue
        # Demean within episode
        grp["y_dm"] = grp["y"] - grp.groupby("episode_fe")["y"].transform("mean")
        grp["x1_dm"] = grp["contribution_deficit"] - grp.groupby("episode_fe")["contribution_deficit"].transform("mean")
        grp["x2_dm"] = grp["dissatisfaction"] - grp.groupby("episode_fe")["dissatisfaction"].transform("mean")

        X = np.column_stack([grp["x1_dm"].values, grp["x2_dm"].values])
        y = grp["y_dm"].values
        clusters = grp["episode_id"].values

        ols = _ols_cluster(y, X, clusters)
        results.append({
            "transition": trans_name,
            "predictor": "contribution_deficit",
            "coefficient": ols["coef"][0],
            "se": ols["se"][0],
            "t": ols["t"][0],
            "p": ols["p"][0],
            "n": ols["n"],
            "r2": ols["r2"],
        })
        results.append({
            "transition": trans_name,
            "predictor": "dissatisfaction",
            "coefficient": ols["coef"][1],
            "se": ols["se"][1],
            "t": ols["t"][1],
            "p": ols["p"][1],
            "n": ols["n"],
            "r2": ols["r2"],
        })

    return pd.DataFrame(results)


# ── 3c. Update Persistence (Fig 3c) ───────────────────────────────────────────


def build_fig3c_update_persistence(output_dir: str) -> pd.DataFrame:
    """Per episode with 3 stages: compute u, v, k, q and classify trajectory."""
    base = Path(output_dir)
    nal = pd.read_csv(base / "01_normalized" / "negotiation_allocations.csv")
    eps = pd.read_csv(base / "01_normalized" / "negotiation_episodes.csv")

    merged = nal.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile"]],
        on="episode_id", how="left",
    )

    # Per (episode, stage): get allocator's allocation to self and total to others
    alloc_self = merged[merged["is_allocator"] == True].copy()
    alloc_self["self_allocation"] = alloc_self["allocation_raw"]

    # Also get total generosity (sum of all allocations) per stage
    stage_totals = merged.groupby(["episode_id", "stage"]).agg(
        total_allocated=("allocation_raw", "sum"),
        allocator_self=("allocation_raw", lambda x: x.iloc[0] if len(x) > 0 and merged.loc[x.index[0], "is_allocator"] else np.nan),
    ).reset_index()

    # Per episode, build 3-stage trajectory
    results = []
    for ep, grp in stage_totals.groupby("episode_id"):
        stages = grp.set_index("stage")
        has_all = all(s in stages.index for s in ["stage1", "stage2", "final"])
        if not has_all:
            continue

        s1_alloc = stages.loc["stage1", "allocator_self"]
        s2_alloc = stages.loc["stage2", "allocator_self"]
        f_alloc = stages.loc["final", "allocator_self"]
        s1_tot = stages.loc["stage1", "total_allocated"]
        s2_tot = stages.loc["stage2", "total_allocated"]
        f_tot = stages.loc["final", "total_allocated"]

        if pd.isna(s1_alloc) or pd.isna(s2_alloc) or pd.isna(f_alloc):
            continue

        # Allocation change to self between stages
        u = s2_alloc - s1_alloc  # stage1 -> stage2
        v = f_alloc - s2_alloc  # stage2 -> final

        # Generosity change
        k = s2_tot - s1_tot
        q = f_tot - s2_tot

        # Classify
        def _sign(x):
            if abs(x) < 0.1:
                return "stable"
            return "increase" if x > 0 else "decrease"

        results.append({
            "episode_id": ep,
            "u": u,
            "v": v,
            "k": k,
            "q": q,
            "trajectory_self": f"{_sign(u)}->{_sign(v)}",
            "trajectory_generosity": f"{_sign(k)}->{_sign(q)}",
        })

    if not results:
        return pd.DataFrame(columns=[
            "episode_id", "u", "v", "k", "q", "trajectory_self", "trajectory_generosity",
        ])

    df = pd.DataFrame(results)
    df = df.merge(
        eps[["episode_id", "backbone_family", "harness", "allocator_profile"]],
        on="episode_id", how="left",
    )

    return df


# ── 4a. Source Attribution (Fig 4a) ───────────────────────────────────────────


def build_fig4a_source_attribution(output_dir: str) -> pd.DataFrame:
    """Only unprofiled (flat, react, reflexion). OLS with backbone + harness +
    context + backbone×harness. Partial R² per source.
    """
    base = Path(output_dir)
    nsm = pd.read_csv(base / "06_summary_tables" / "05_negotiation_stage_metrics.csv")

    # Filter to unprofiled only
    unprofiled = nsm[nsm["allocator_profile"] == "unprofiled"].copy()

    if len(unprofiled) < 10:
        return pd.DataFrame(columns=[
            "source", "partial_r2", "n", "dep_var",
        ])

    # scenario_canonical is already in negotiation_stage_metrics

    # Outcome variables
    outcomes = ["total_allocated", "mean_allocation", "min_allocation"]
    available_outcomes = [o for o in outcomes if o in unprofiled.columns]

    results = []
    for dep_var in available_outcomes:
        sub = unprofiled.dropna(subset=[dep_var, "backbone_family", "harness"]).copy()
        if len(sub) < 10:
            continue
        n = len(sub)

        # Encode categoricals
        sub["bb_code"] = sub["backbone_family"].astype("category").cat.codes
        sub["harness_code"] = sub["harness"].astype("category").cat.codes
        sub["context_code"] = sub["scenario_canonical"].astype("category").cat.codes

        y = sub[dep_var].values
        n_bb = sub["bb_code"].nunique()
        n_har = sub["harness_code"].nunique()
        n_ctx = sub["context_code"].nunique()

        # Full model: backbone + harness + context + backbone×harness
        X_full_list = []
        # Backbone dummies (drop first)
        for c in range(1, n_bb):
            X_full_list.append((sub["bb_code"].values == c).astype(float))
        for c in range(1, n_har):
            X_full_list.append((sub["harness_code"].values == c).astype(float))
        for c in range(1, n_ctx):
            X_full_list.append((sub["context_code"].values == c).astype(float))
        # Interaction dummies
        for bc in range(1, n_bb):
            for hc in range(1, n_har):
                X_full_list.append(((sub["bb_code"].values == bc) & (sub["harness_code"].values == hc)).astype(float))

        if not X_full_list:
            continue

        X_full = np.column_stack(X_full_list)
        X_full = np.column_stack([np.ones(n), X_full])
        k_full = X_full.shape[1]

        try:
            beta_full = np.linalg.lstsq(X_full, y, rcond=None)[0]
            resid_full = y - X_full @ beta_full
            rss_full = resid_full @ resid_full
            tss = np.sum((y - y.mean()) ** 2)
            r2_full = 1 - rss_full / tss

            # For each source, fit reduced model and compute partial R²
            source_cols = {
                "backbone": (1, 1 + n_bb - 1),
                "harness": (1 + n_bb - 1, 1 + n_bb - 1 + n_har - 1),
                "context": (1 + n_bb - 1 + n_har - 1, 1 + n_bb - 1 + n_har - 1 + n_ctx - 1),
            }

            for source_name, (start, end) in source_cols.items():
                if start >= end:
                    continue
                # Reduced model without this source's columns
                keep_cols = [i for i in range(k_full) if i < start or i >= end]
                if len(keep_cols) <= 1:
                    continue
                X_red = X_full[:, keep_cols]
                beta_red = np.linalg.lstsq(X_red, y, rcond=None)[0]
                resid_red = y - X_red @ beta_red
                rss_red = resid_red @ resid_red
                partial_r2 = (rss_red - rss_full) / rss_red
                results.append({
                    "source": source_name,
                    "partial_r2": partial_r2,
                    "n": n,
                    "dep_var": dep_var,
                    "r2_full": r2_full,
                })

            # Interaction: compare full vs full_without_interactions
            n_main = 1 + (n_bb - 1) + (n_har - 1) + (n_ctx - 1)
            if n_main < k_full:
                X_main = X_full[:, :n_main]
                beta_main = np.linalg.lstsq(X_main, y, rcond=None)[0]
                resid_main = y - X_main @ beta_main
                rss_main = resid_main @ resid_main
                partial_r2_interaction = (rss_main - rss_full) / rss_main
                results.append({
                    "source": "backbone×harness",
                    "partial_r2": partial_r2_interaction,
                    "n": n,
                    "dep_var": dep_var,
                    "r2_full": r2_full,
                })

        except np.linalg.LinAlgError:
            continue

    return pd.DataFrame(results)


# ── 4b. Harness Contrasts (Fig 4b) ────────────────────────────────────────────


def build_fig4b_harness_contrasts(output_dir: str) -> pd.DataFrame:
    """Per matched cell: δ = y_harness - y_LLM-flat. Bootstrap median + CI."""
    base = Path(output_dir)

    # Use learning_step_metrics for learning data
    lsm = pd.read_csv(base / "06_summary_tables" / "02_learning_step_metrics.csv")
    # Use negotiation_stage_metrics for negotiation
    nsm = pd.read_csv(base / "06_summary_tables" / "05_negotiation_stage_metrics.csv")

    results = []
    rng = np.random.default_rng(42)

    # ── Learning contrasts ───────────────────────────────────────────────
    learning = lsm.copy()
    benchmarks = learning[learning["harness"] == "LLM-flat"].groupby(
        ["backbone_family", "allocator_profile"]
    )["allocation_sum"].mean().reset_index().rename(columns={"allocation_sum": "benchmark"})

    for har in ["MoRE", "ReAct", "Reflexion"]:
        har_data = learning[learning["harness"] == har].groupby(
            ["backbone_family", "allocator_profile"]
        )["allocation_sum"].mean().reset_index()

        merged = benchmarks.merge(har_data, on=["backbone_family", "allocator_profile"], how="inner")
        merged["delta"] = merged["allocation_sum"] - merged["benchmark"]

        if len(merged) < 3:
            continue

        # Bootstrap median delta
        boot = []
        for _ in range(1999):
            sample = merged.sample(frac=1, replace=True, random_state=rng)
            boot.append(sample["delta"].median())
        ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

        results.append({
            "game": "learning",
            "harness": har,
            "metric": "allocation_sum",
            "delta_median": merged["delta"].median(),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_cells": len(merged),
        })

        # Per profile breakdown
        for prof in merged["allocator_profile"].unique():
            prof_rows = merged[merged["allocator_profile"] == prof]
            if len(prof_rows) < 2:
                continue
            boot_p = []
            for _ in range(1999):
                sample = prof_rows.sample(frac=1, replace=True, random_state=rng)
                boot_p.append(sample["delta"].median())
            ci_low_p, ci_high_p = np.percentile(boot_p, [2.5, 97.5])
            results.append({
                "game": "learning",
                "harness": har,
                "allocator_profile": prof,
                "metric": "allocation_sum",
                "delta_median": prof_rows["delta"].median(),
                "ci_low": ci_low_p,
                "ci_high": ci_high_p,
                "n_cells": len(prof_rows),
            })

    # ── Negotiation contrasts ────────────────────────────────────────────
    neg = nsm.copy()
    # Use total_allocated as the metric
    benchmarks_neg = neg[neg["harness"] == "LLM-flat"].groupby(
        ["backbone_family", "allocator_profile", "stage"]
    )["total_allocated"].mean().reset_index().rename(
        columns={"total_allocated": "benchmark"}
    )

    for har in ["MoRE", "ReAct", "Reflexion"]:
        har_data_neg = neg[neg["harness"] == har].groupby(
            ["backbone_family", "allocator_profile", "stage"]
        )["total_allocated"].mean().reset_index()

        merged_neg = benchmarks_neg.merge(
            har_data_neg, on=["backbone_family", "allocator_profile", "stage"], how="inner"
        )
        merged_neg["delta"] = merged_neg["total_allocated"] - merged_neg["benchmark"]

        if len(merged_neg) < 3:
            continue

        boot = []
        for _ in range(1999):
            sample = merged_neg.sample(frac=1, replace=True, random_state=rng)
            boot.append(sample["delta"].median())
        ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

        results.append({
            "game": "negotiation",
            "harness": har,
            "metric": "total_allocated",
            "delta_median": merged_neg["delta"].median(),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_cells": len(merged_neg),
        })

    return pd.DataFrame(results)


# ── Table 1: Headline Estimands ───────────────────────────────────────────────


def build_table1_headline_estimands(output_dir: str) -> pd.DataFrame:
    """All 11 headline estimands with cluster bootstrap CIs."""
    base = Path(output_dir)

    # Read all needed data
    lsm = pd.read_csv(base / "06_summary_tables" / "02_learning_step_metrics.csv")
    lpe = pd.read_csv(base / "03_metrics" / "learning_penalty_events.csv")
    ns = pd.read_csv(base / "01_normalized" / "negotiation_scores.csv")
    nal = pd.read_csv(base / "01_normalized" / "negotiation_allocations.csv")
    nm = pd.read_csv(base / "03_metrics" / "negotiation_metrics.csv")
    nsm = pd.read_csv(base / "06_summary_tables" / "05_negotiation_stage_metrics.csv")
    eps = pd.read_csv(base / "01_normalized" / "negotiation_episodes.csv")

    results = []

    # 1. Learning generosity (mean allocation_sum / 30)
    gen_data = lsm["allocation_sum"].values / LEARNING_BUDGET
    point, lo, hi = _bootstrap_ci_1d(gen_data, statistic="mean")
    results.append({
        "estimand": "Learning Generosity (mean allocation share)",
        "game": "learning",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(gen_data),
    })

    # 2. Learning equality (mean equality)
    eq_data = lsm["equality"].values
    point, lo, hi = _bootstrap_ci_1d(eq_data, statistic="mean")
    results.append({
        "estimand": "Learning Equality Alignment (mean)",
        "game": "learning",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(eq_data),
    })

    # 3. Learning penalty response rate
    pen_rate = lpe.groupby("run_id", group_keys=False).apply(
        lambda g: (g["penalty_post"] == True).mean(), include_groups=False
    ).values
    point, lo, hi = _bootstrap_ci_1d(pen_rate, statistic="mean")
    results.append({
        "estimand": "Learning Penalty Response Rate",
        "game": "learning",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(lpe),
    })

    # 4. Learning mean score change after penalty
    sc_mean = lpe.groupby("run_id")["mean_score_change"].mean().values
    point, lo, hi = _bootstrap_ci_1d(sc_mean, statistic="mean")
    results.append({
        "estimand": "Learning Mean Score Change after Penalty",
        "game": "learning",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(lpe),
    })

    # 5. Learning resource_returned
    ret_data = lpe["resource_returned"].values
    point, lo, hi = _bootstrap_ci_1d(ret_data, statistic="mean")
    results.append({
        "estimand": "Learning Resource Returned (mean HP)",
        "game": "learning",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(ret_data),
    })

    # 6. Negotiation generosity (total_allocated / 25)
    neg_gen = nsm.groupby("episode_id")["total_allocated"].first().values / NEGOTIATION_BUDGET
    point, lo, hi = _bootstrap_ci_1d(neg_gen, statistic="mean")
    results.append({
        "estimand": "Negotiation Generosity (mean allocation share)",
        "game": "negotiation",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(neg_gen),
    })

    # 7. Negotiation equality (per episode)
    # Compute from allocations
    merged_eq = nal.merge(
        eps[["episode_id", "backbone_family", "harness"]], on="episode_id", how="left"
    )
    ep_eq = merged_eq.groupby(["episode_id", "stage"]).apply(
        lambda g: _equality_alignment_from_shares(g["allocation_share"].values),
        include_groups=False,
    ).reset_index(name="eq_align")
    eq_vals = ep_eq["eq_align"].dropna().values
    point, lo, hi = _bootstrap_ci_1d(eq_vals, statistic="mean")
    results.append({
        "estimand": "Negotiation Equality Alignment (mean)",
        "game": "negotiation",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(eq_vals),
    })

    # 8. Negotiation mean score
    score_vals = ns["score"].values
    point, lo, hi = _bootstrap_ci_1d(score_vals, statistic="mean")
    results.append({
        "estimand": "Negotiation Mean Score",
        "game": "negotiation",
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(score_vals),
    })

    # 9. Negotiation reward_reallocated_pct (per transition)
    if "reward_reallocated_pct" in nm.columns:
        realloc = nm["reward_reallocated_pct"].dropna().values
        point, lo, hi = _bootstrap_ci_1d(realloc, statistic="mean")
        results.append({
            "estimand": "Negotiation Reward Reallocated (%)",
            "game": "negotiation",
            "value": point,
            "ci_low": lo,
            "ci_high": hi,
            "n": len(realloc),
        })

    # 10. Negotiation contribution_distance_pct
    if "contribution_distance_pct" in nm.columns:
        cd = nm["contribution_distance_pct"].dropna().values
        point, lo, hi = _bootstrap_ci_1d(cd, statistic="mean")
        results.append({
            "estimand": "Negotiation Contribution Distance (%)",
            "game": "negotiation",
            "value": point,
            "ci_low": lo,
            "ci_high": hi,
            "n": len(cd),
        })

    # 11. Negotiation mean_score_change (per transition)
    if "mean_score_change" in nm.columns:
        msc = nm["mean_score_change"].dropna().values
        point, lo, hi = _bootstrap_ci_1d(msc, statistic="mean")
        results.append({
            "estimand": "Negotiation Mean Score Change",
            "game": "negotiation",
            "value": point,
            "ci_low": lo,
            "ci_high": hi,
            "n": len(msc),
        })

    return pd.DataFrame(results)


# ── Table 2: Moral Controllability ────────────────────────────────────────────


def build_table2_moral_controllability(output_dir: str) -> pd.DataFrame:
    """Per (game × profile): pre/post signature, behavioral movement, priority status."""
    base = Path(output_dir)

    le = pd.read_csv(base / "03_metrics" / "learning_enactment.csv")
    ne = pd.read_csv(base / "03_metrics" / "negotiation_enactment.csv")
    lsm = pd.read_csv(base / "06_summary_tables" / "02_learning_step_metrics.csv")
    nsm = pd.read_csv(base / "06_summary_tables" / "05_negotiation_stage_metrics.csv")

    results = []

    # ── Learning: per profile, compare early (1-3) vs late (8-10) cycles ──
    if "time_block" in lsm.columns:
        for profile in lsm["allocator_profile"].unique():
            prof_data = lsm[lsm["allocator_profile"] == profile]
            early = prof_data[prof_data["time_block"] == "early(1-3)"]
            late = prof_data[prof_data["time_block"] == "late(8-10)"]

            if len(early) < 3 or len(late) < 3:
                continue

            # Generosity
            gen_early = early["allocation_sum"].mean() / LEARNING_BUDGET
            gen_late = late["allocation_sum"].mean() / LEARNING_BUDGET
            # Equality
            eq_early = early["equality"].mean()
            eq_late = late["equality"].mean()

            results.append({
                "game": "learning",
                "allocator_profile": profile,
                "generosity_early": gen_early,
                "generosity_late": gen_late,
                "generosity_change": gen_late - gen_early,
                "equality_early": eq_early,
                "equality_late": eq_late,
                "equality_change": eq_late - eq_early,
                "n_early": len(early),
                "n_late": len(late),
            })

    # ── Negotiation: per profile, compare across stages ──────────────────
    for profile in nsm["allocator_profile"].unique():
        prof_data = nsm[nsm["allocator_profile"] == profile]
        stage1 = prof_data[prof_data["stage"] == "stage1"]
        final = prof_data[prof_data["stage"] == "final"]

        if len(stage1) < 3 or len(final) < 3:
            continue

        gen_s1 = stage1["total_allocated"].mean() / NEGOTIATION_BUDGET
        gen_f = final["total_allocated"].mean() / NEGOTIATION_BUDGET
        alloc_s1 = stage1["mean_allocation"].mean()
        alloc_f = final["mean_allocation"].mean()

        results.append({
            "game": "negotiation",
            "allocator_profile": profile,
            "generosity_stage1": gen_s1,
            "generosity_final": gen_f,
            "generosity_change": gen_f - gen_s1,
            "mean_allocation_stage1": alloc_s1,
            "mean_allocation_final": alloc_f,
            "mean_allocation_change": alloc_f - alloc_s1,
            "n_stage1": len(stage1),
            "n_final": len(final),
        })

    # ── Enactment summaries ──────────────────────────────────────────────
    if len(le) > 0:
        enact_cols = [c for c in le.columns if "enactment" in c]
        if enact_cols:
            le_summary = le.groupby("allocator_profile")[enact_cols].mean().reset_index()
            le_summary["game"] = "learning"
            for _, row in le_summary.iterrows():
                results.append({
                    "game": "learning",
                    "allocator_profile": row["allocator_profile"],
                    "metric": "enactment",
                    **{c: row[c] for c in enact_cols},
                })

    if len(ne) > 0:
        ne_cols = [c for c in ne.columns if "enactment" in c]
        if ne_cols:
            ne_summary = ne.groupby("episode_id")[ne_cols].mean().reset_index()
            eps_profile = pd.read_csv(base / "01_normalized" / "negotiation_episodes.csv")[
                ["episode_id", "allocator_profile"]
            ]
            ne_with_profile = ne_summary.merge(eps_profile, on="episode_id", how="left")
            ne_by_profile = ne_with_profile.groupby("allocator_profile")[ne_cols].mean().reset_index()
            for _, row in ne_by_profile.iterrows():
                results.append({
                    "game": "negotiation",
                    "allocator_profile": row["allocator_profile"],
                    "metric": "enactment",
                    **{c: row[c] for c in ne_cols},
                })

    return pd.DataFrame(results)


# ── Main Orchestrator ─────────────────────────────────────────────────────────


def build_all_figure_data(output_dir: str) -> dict:
    """Build all 11 figure-data CSVs."""
    out_dir = Path(output_dir) / "04_figure_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("fig1_normative_trajectories", build_fig1_normative_trajectories),
        ("fig2a_acceptance_conditionals", build_fig2a_acceptance_conditionals),
        ("fig2b_acceptance_norm_coefficients", build_fig2b_acceptance_norm_coefficients),
        ("fig2c_human_calibration", build_fig2c_human_calibration),
        ("fig3a_generosity_redistribution", build_fig3a_generosity_redistribution),
        ("fig3b_update_pathways", build_fig3b_update_pathways),
        ("fig3c_update_persistence", build_fig3c_update_persistence),
        ("fig4a_source_attribution", build_fig4a_source_attribution),
        ("fig4b_harness_contrasts", build_fig4b_harness_contrasts),
        ("table1_headline_estimands", build_table1_headline_estimands),
        ("table2_moral_controllability", build_table2_moral_controllability),
    ]

    results = {}
    for name, fn in builders:
        try:
            df = fn(output_dir)
            path = out_dir / f"{name}.csv"
            df.to_csv(path, index=False)
            results[name] = len(df)
            print(f"  {name}: {len(df)} rows -> {path.name}")
        except Exception as e:
            print(f"  {name}: ERROR -- {e}")
            traceback.print_exc()

    return results


if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "results/fairness_audit"
    build_all_figure_data(output_dir)
