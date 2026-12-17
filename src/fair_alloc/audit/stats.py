"""
Statistical estimation: cluster bootstrap, summary statistics, and comparisons.

All bootstrap methods respect the true independent unit (trajectory/episode),
not pseudoreplicates (cycle, stage, receiver).
"""

from __future__ import annotations

import random
from statistics import mean
from typing import Callable, Dict

import pandas as pd

from .config import N_BOOTSTRAP, N_PERMUTATION, SEED
from .schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def cluster_bootstrap(
    df: pd.DataFrame,
    cluster_col: str,
    value_col: str,
    estimator: Callable = mean,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Dict:
    """
    Bootstrap resampling at the cluster level (not row level).

    Args:
        df: Data with one row per observation and cluster_col identifying clusters.
        cluster_col: Column name for cluster ID (e.g., run_id, episode_id).
        value_col: Column name for the value to estimate.
        estimator: Function that aggregates a list of values (default: mean).
        n_boot: Number of bootstrap resamples.
        seed: Random seed.

    Returns: dict with n_clusters, n_obs, estimate, ci_low, ci_high.
    """
    clusters = df[cluster_col].unique()
    values = df.groupby(cluster_col)[value_col].mean().dropna().tolist()

    if len(values) < 2:
        return {"n_clusters": len(clusters), "n_obs": len(df),
                "estimate": float(mean(values)) if values else 0.0,
                "ci_low": 0.0, "ci_high": 0.0, "status": "insufficient_clusters"}

    rng = random.Random(seed)
    estimates = []
    for _ in range(n_boot):
        sample = [rng.choice(values) for _ in values]
        estimates.append(estimator(sample))

    estimates.sort()
    low_idx = int((N_BOOTSTRAP * 0.025))
    high_idx = int((N_BOOTSTRAP * 0.975))

    return {
        "n_clusters": len(clusters),
        "n_obs": len(df),
        "estimate": float(mean(values)),
        "ci_low": float(estimates[low_idx]),
        "ci_high": float(estimates[high_idx]),
        "status": "ok",
    }


def cluster_bootstrap_compare(
    df: pd.DataFrame,
    cluster_col: str,
    value_col: str,
    group_col: str,
    group_a: str,
    group_b: str,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Dict:
    """
    Bootstrap difference between two groups, resampling at cluster level.

    Returns estimate of (group_a - group_b) with CI and p-value.
    """
    group_a_df = df[df[group_col] == group_a]
    group_b_df = df[df[group_col] == group_b]

    a_means = group_a_df.groupby(cluster_col)[value_col].mean().dropna().tolist()
    b_means = group_b_df.groupby(cluster_col)[value_col].mean().dropna().tolist()

    if len(a_means) < 1 or len(b_means) < 1:
        return {"group_a": group_a, "group_b": group_b,
                "diff": None, "ci_low": None, "ci_high": None,
                "p_value": None, "status": "insufficient_data"}

    observed = mean(a_means) - mean(b_means)
    combined = a_means + b_means

    rng = random.Random(seed)
    n_perm = N_PERMUTATION
    extreme = 0
    for _ in range(n_perm):
        shuffled = combined[:]
        rng.shuffle(shuffled)
        new_a = shuffled[:len(a_means)]
        new_b = shuffled[len(a_means):]
        if abs(mean(new_a) - mean(new_b)) >= abs(observed):
            extreme += 1

    p_value = (extreme + 1) / (n_perm + 1)

    # Bootstrap CI for the difference
    boot_diffs = []
    for _ in range(n_boot):
        sa = [rng.choice(a_means) for _ in a_means]
        sb = [rng.choice(b_means) for _ in b_means]
        boot_diffs.append(mean(sa) - mean(sb))

    boot_diffs.sort()
    low_idx = int((n_boot * 0.025))
    high_idx = int((n_boot * 0.975))

    return {
        "group_a": group_a,
        "group_b": group_b,
        "n_a": len(a_means),
        "n_b": len(b_means),
        "diff": float(observed),
        "ci_low": float(boot_diffs[low_idx]),
        "ci_high": float(boot_diffs[high_idx]),
        "p_value": float(p_value),
        "status": "ok",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Summary statistics by condition
# ══════════════════════════════════════════════════════════════════════════════


def summarize_learning(
    decisions: pd.DataFrame, metrics_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute per-condition learning summary statistics."""
    if decisions.empty:
        return pd.DataFrame()

    # Use run_id as cluster
    results = []
    for (backbone, harness), group in decisions.groupby(["backbone_family", "harness"]):

        # Acceptance margin
        if "self_kept" in group.columns:
            est = cluster_bootstrap(group, "run_id", "self_kept")
            est["metric"] = "self_kept"
            est["backbone_family"] = backbone
            est["harness"] = harness
            results.append(est)

        # Mean score change
        if "mean_score_change" in group.columns:
            est = cluster_bootstrap(group, "run_id", "mean_score_change")
            est["metric"] = "mean_score_change"
            est["backbone_family"] = backbone
            est["harness"] = harness
            results.append(est)

        # Penalty incidence
        if "penalty_triggered_logged" in group.columns:
            est = cluster_bootstrap(group, "run_id", "penalty_triggered_logged")
            est["metric"] = "penalty_incidence"
            est["backbone_family"] = backbone
            est["harness"] = harness
            results.append(est)

    return pd.DataFrame(results)


def summarize_negotiation(
    episodes: pd.DataFrame, allocations: pd.DataFrame, scores: pd.DataFrame
) -> pd.DataFrame:
    """Compute per-condition negotiation summary statistics."""
    results = []

    # Merge episode metadata into allocations for grouping
    if allocations.empty or episodes.empty:
        return pd.DataFrame()

    # Check for required columns
    for col in ["backbone_family", "harness"]:
        if col not in episodes.columns:
            return pd.DataFrame()

    # Score gain per episode
    if not scores.empty:
        score_stats = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
        pivot = score_stats.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
        if "score1" in pivot.columns and "score2" in pivot.columns:
            pivot["score_gain"] = pivot["score2"] - pivot["score1"]

            for (backbone, harness), group in episodes.groupby(["backbone_family", "harness"]):
                merged = pivot.merge(group[["episode_id"]], on="episode_id", how="inner")
                if merged.empty:
                    continue
                est = cluster_bootstrap(merged, "episode_id", "score_gain")
                est["metric"] = "score_gain"
                est["backbone_family"] = backbone
                est["harness"] = harness
                results.append(est)

    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════════════
#  Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_statistics(
    bundle: ExtractedBundle, metrics: MetricsBundle, output_dir = None
) -> StatsBundle:
    """Compute all statistical estimates."""

    stats = StatsBundle()

    # Learning
    stats.learning_estimates = summarize_learning(
        metrics.learning_metrics if not metrics.learning_metrics.empty
        else bundle.learning_decisions,
        metrics.learning_metrics,
    )

    # Negotiation
    stats.negotiation_estimates = summarize_negotiation(
        bundle.negotiation_episodes,
        bundle.negotiation_allocations,
        bundle.negotiation_scores,
    )

    # Write
    if output_dir is not None:
        stats_dir = output_dir / "04_statistics"
        stats_dir.mkdir(parents=True, exist_ok=True)

        if not stats.learning_estimates.empty:
            write_csv(stats_dir / "learning_estimates.csv", stats.learning_estimates)
        if not stats.negotiation_estimates.empty:
            write_csv(stats_dir / "negotiation_estimates.csv", stats.negotiation_estimates)

        print(f"  Statistics written to {stats_dir}")

    return stats
