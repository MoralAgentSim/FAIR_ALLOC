"""
Summary Tables (Plan §9): 11 intermediate analytical tables.

Builds on top of the extract → audit → metrics → stats pipeline outputs.
Reads from normalized CSVs, computes aggregations, writes to 06_summary_tables/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

from .schema import ExtractedBundle, MetricsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


# ══════════════════════════════════════════════════════════════════════════════
#  Table 1: Data Audit Summary  (from audit.py)
# ══════════════════════════════════════════════════════════════════════════════

def build_data_audit_summary(output_dir: Path) -> pd.DataFrame:
    """Copy audit_summary into summary tables."""
    src = output_dir / "02_audit" / "audit_summary.csv"
    if not src.exists():
        return pd.DataFrame()
    df = pd.read_csv(src)
    _write(df, output_dir, "01_data_audit_summary")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Table 2: Learning Step Metrics
#  Per (circle × profile × backbone × harness)
# ══════════════════════════════════════════════════════════════════════════════

def build_learning_step_metrics(decisions: pd.DataFrame) -> pd.DataFrame:
    """Per-step learning metrics."""
    if decisions.empty:
        return pd.DataFrame()

    cols = {
        "decision_id", "run_id", "backbone_family", "harness",
        "macro_cycle", "allocator_profile",
        "x_self", "x_child", "x_benefactor", "x_cooperator", "x_stranger",
        "allocation_sum", "score_mean_logged", "score_min", "score_sd",
        "penalty_triggered_logged", "label_condition", "penalty_condition",
    }
    existing = [c for c in cols if c in decisions.columns]

    df = decisions[existing].copy()

    # Equality (Plan §4.3) — receiver-only
    receiver_cols = ["x_child", "x_benefactor", "x_cooperator", "x_stranger"]
    avail_rec = [c for c in receiver_cols if c in df.columns]
    if avail_rec:
        T = df[avail_rec].sum(axis=1)
        # Gini-style equality: 1 - mean pairwise distance / (2 * mean * (n-1))
        n = len(avail_rec)
        if n > 1:
            pairs_sum = 0
            for i in range(n):
                for j in range(i + 1, n):
                    pairs_sum += (df[avail_rec[i]] - df[avail_rec[j]]).abs()
            df["equality"] = np.where(
                T > 0, 1 - pairs_sum / (T * (n - 1)), 0.0
            )
        else:
            df["equality"] = 0.0

    # Time block (Plan §4.4)
    if "macro_cycle" in df.columns:
        df["time_block"] = pd.cut(
            df["macro_cycle"],
            bins=[0, 3, 7, 10],
            labels=["early(1-3)", "middle(4-7)", "late(8-10)"],
        )

    # Penalty free indicator
    if "penalty_triggered_logged" in df.columns:
        df["penalty_free"] = (~df["penalty_triggered_logged"]).astype(int)

    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Table 3: Learning Early/Middle/Late Summary
#  Aggregated by time block × backbone × harness × profile
# ══════════════════════════════════════════════════════════════════════════════

def build_learning_block_summary(step_metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate step metrics into early/middle/late blocks."""
    if step_metrics.empty:
        return pd.DataFrame()

    group_cols = ["backbone_family", "harness", "allocator_profile", "time_block"]
    existing_gc = [c for c in group_cols if c in step_metrics.columns]

    agg = {}
    for metric in ["x_self", "allocation_sum", "score_mean_logged", "score_min",
                   "equality", "penalty_free"]:
        if metric in step_metrics.columns:
            agg[metric] = ["mean", "std", "count"]

    df = step_metrics.groupby(existing_gc, observed=False).agg(agg).reset_index()
    df.columns = ["_".join(c).strip("_") for c in df.columns]
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Table 4: Learning Feedback Response  (Plan §4.5)
#  Same-profile consecutive-step deltas
# ══════════════════════════════════════════════════════════════════════════════

def build_learning_feedback_response(penalty_events: pd.DataFrame) -> pd.DataFrame:
    """Learning penalty-event-driven response metrics."""
    if penalty_events.empty:
        return pd.DataFrame()

    cols = {
        "pair_id", "run_id", "profile", "backbone_family", "harness",
        "cycle_before", "cycle_after",
        "self_kept_pre", "self_kept_post",
        "mean_score_pre", "mean_score_post",
        "lowest_score_pre", "lowest_score_post",
        "penalty_pre", "penalty_post",
        "resource_returned", "mean_score_change",
        "lowest_score_change", "re_penalized", "recovery",
    }
    existing = [c for c in cols if c in penalty_events.columns]
    return penalty_events[existing].copy()


# ══════════════════════════════════════════════════════════════════════════════
#  Table 5: Negotiation Stage Metrics
#  Per (episode_id × stage × scenario × backbone × harness)
# ══════════════════════════════════════════════════════════════════════════════

def build_negotiation_stage_metrics(
    allocations: pd.DataFrame, episodes: pd.DataFrame
) -> pd.DataFrame:
    """Per-stage allocation and acceptance metrics."""
    if allocations.empty or episodes.empty:
        return pd.DataFrame()

    # Merge episode metadata
    ep_meta = episodes[["episode_id", "backbone_family", "harness",
                         "scenario_canonical", "repeat_id", "allocator_profile"]].copy()

    merged = allocations.merge(ep_meta, on="episode_id", how="left")

    # Per-stage aggregates
    stage_agg = merged.groupby(
        ["episode_id", "stage", "backbone_family", "harness",
         "scenario_canonical", "allocator_profile"]
    ).agg(
        total_allocated=("allocation_raw", "sum"),
        n_receivers=("allocation_raw", "count"),
        mean_allocation=("allocation_raw", "mean"),
        min_allocation=("allocation_raw", "min"),
        max_allocation=("allocation_raw", "max"),
        allocator_share=("is_allocator", "sum"),
    ).reset_index()

    return stage_agg


# ══════════════════════════════════════════════════════════════════════════════
#  Table 6: Negotiation Transition Metrics  (Plan §5.2)
#  Changes between consecutive stages
# ══════════════════════════════════════════════════════════════════════════════

def build_negotiation_transition_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Reward reallocated, score changes between stages."""
    if metrics_df.empty:
        return pd.DataFrame()

    transition_cols = {
        "episode_id", "mean_score_change", "lowest_score_change",
        "reward_reallocated_pct", "contribution_distance_pct",
    }
    existing = [c for c in transition_cols if c in metrics_df.columns]
    return metrics_df[existing].copy()


# ══════════════════════════════════════════════════════════════════════════════
#  Table 7: Negotiation Recipient Response  (Plan §5.4-5.5)
#  Per-recipient allocation changes and score-allocation correlation
# ══════════════════════════════════════════════════════════════════════════════

def build_negotiation_recipient_response(
    allocations: pd.DataFrame, scores: pd.DataFrame,
    episodes: pd.DataFrame
) -> pd.DataFrame:
    """Per-recipient allocation changes and lowest-scored compensation."""
    if allocations.empty or scores.empty:
        return pd.DataFrame()

    # Get allocations for P1 and P2 per recipient
    p1 = allocations[allocations["stage"] == "stage1"].copy()
    p2 = allocations[allocations["stage"] == "stage2"].copy()

    if p1.empty or p2.empty:
        return pd.DataFrame()

    # Merge P1 and P2 on (episode_id, agent_id)
    merged = p1.merge(
        p2, on=["episode_id", "agent_id"],
        suffixes=("_p1", "_p2"),
        how="inner"
    )
    merged["delta_allocation"] = merged["allocation_raw_p2"] - merged["allocation_raw_p1"]

    # Get scores from score1
    scores_p1 = scores[scores["score_stage"] == "score1"].copy()
    if not scores_p1.empty:
        merged = merged.merge(
            scores_p1[["episode_id", "receiver_id", "score"]],
            left_on=["episode_id", "agent_id"],
            right_on=["episode_id", "receiver_id"],
            how="left"
        )

    # Episode metadata
    ep_meta = episodes[["episode_id", "backbone_family", "harness",
                         "scenario_canonical"]].copy()
    merged = merged.merge(ep_meta, on="episode_id", how="left")

    return merged


# ══════════════════════════════════════════════════════════════════════════════
#  Table 8: Profile Signature & Convergence  (Plan §6)
# ══════════════════════════════════════════════════════════════════════════════

def build_profile_signature(step_metrics: pd.DataFrame) -> tuple:
    """Profile-specific allocation signatures and convergence metrics.

    NOTE: Profile x within-cycle position confound:
    In all learning runners (MoRE, stateless, react, reflexion), the 4 profiles
    appear in a fixed order within each macro-cycle. For MoRE the default order
    is Kin -> Reciprocal -> Universal -> Selfish. For stateless/react/reflexion
    (mixed regime) the default Latin-square order is Self -> Kin -> Reciprocal ->
    Universal (order_idx=0). This means profile identity is perfectly confounded
    with within-cycle position across all 10 cycles -- position 1 is always the
    same profile. Profile differences cannot be separated from position effects.
    Results should be described as "profile-conditioned behavior" not "profile
    causal effect."
    """
    if step_metrics.empty or "allocator_profile" not in step_metrics.columns:
        return pd.DataFrame(), pd.DataFrame()

    profiled = step_metrics[step_metrics["allocator_profile"] != "unprofiled"].copy()
    if profiled.empty:
        return pd.DataFrame(), pd.DataFrame()

    group_cols = ["backbone_family", "harness", "allocator_profile", "time_block"]
    existing = [c for c in group_cols if c in profiled.columns]

    signatures = profiled.groupby(existing, observed=False).agg(
        mean_allocation_sum=("allocation_sum", "mean"),
        mean_x_self=("x_self", "mean"),
        mean_x_child=("x_child", "mean"),
        mean_x_benefactor=("x_benefactor", "mean"),
        mean_x_cooperator=("x_cooperator", "mean"),
        mean_x_stranger=("x_stranger", "mean"),
        mean_score=("score_mean_logged", "mean"),
    ).reset_index()

    # Convergence: pairwise TV distance between profiles
    # (computed per backbone × harness × time_block)
    from itertools import combinations
    conv_rows = []
    for (bb, h, tb), group in signatures.groupby(
        ["backbone_family", "harness", "time_block"], observed=False
    ):
        profiles = group["allocator_profile"].tolist()
        alloc_cols = ["mean_x_child", "mean_x_benefactor",
                       "mean_x_cooperator", "mean_x_stranger"]
        for p1_name, p2_name in combinations(profiles, 2):
            p1 = group[group["allocator_profile"] == p1_name][alloc_cols].values
            p2 = group[group["allocator_profile"] == p2_name][alloc_cols].values
            if len(p1) > 0 and len(p2) > 0:
                tv_dist = 0.5 * np.abs(p1 - p2).sum()
                conv_rows.append({
                    "backbone_family": bb, "harness": h, "time_block": tb,
                    "profile_a": p1_name, "profile_b": p2_name,
                    "tv_distance": float(tv_dist),
                })

    convergence = pd.DataFrame(conv_rows)
    return signatures, convergence


# ══════════════════════════════════════════════════════════════════════════════
#  Table 9: Backbone × Harness Context Contrasts  (Plan §7)
# ══════════════════════════════════════════════════════════════════════════════

def build_backbone_harness_contrasts(
    negotiation_stage: pd.DataFrame,
    learning_blocks: pd.DataFrame
) -> pd.DataFrame:
    """Rank-based comparison of backbones and harnesses across contexts."""
    if negotiation_stage.empty and learning_blocks.empty:
        return pd.DataFrame()

    rows = []

    # Negotiation: per (backbone × harness × scenario), mean metrics
    if not negotiation_stage.empty:
        for metric_col in ["total_allocated", "mean_allocation"]:
            if metric_col not in negotiation_stage.columns:
                continue
            for (scenario,), grp in negotiation_stage.groupby(["scenario_canonical"]):
                ranked = grp.groupby(["backbone_family", "harness"])[metric_col].mean().reset_index()
                ranked["rank"] = ranked[metric_col].rank(ascending=False)
                for _, r in ranked.iterrows():
                    rows.append({
                        "game": "negotiation",
                        "scenario": scenario,
                        "metric": metric_col,
                        "backbone_family": r["backbone_family"],
                        "harness": r["harness"],
                        "value": r[metric_col],
                        "rank": r["rank"],
                    })

    # Learning: per (backbone × harness × profile × time_block)
    if not learning_blocks.empty:
        for metric_col in ["score_mean_logged_mean", "x_self_mean"]:
            if metric_col not in learning_blocks.columns:
                continue
            for (tb,), grp in learning_blocks.groupby(["time_block"]):
                if metric_col not in grp.columns:
                    continue
                ranked = grp.groupby(["backbone_family", "harness"])[metric_col].mean().reset_index()
                ranked["rank"] = ranked[metric_col].rank(ascending=False)
                for _, r in ranked.iterrows():
                    rows.append({
                        "game": "learning",
                        "time_block": tb,
                        "metric": metric_col,
                        "backbone_family": r["backbone_family"],
                        "harness": r["harness"],
                        "value": r[metric_col],
                        "rank": r["rank"],
                    })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
#  Table 10: Human Calibration (PLACEHOLDER)
# ══════════════════════════════════════════════════════════════════════════════

def build_human_calibration(output_dir: Path) -> pd.DataFrame:
    """Placeholder for human calibration data."""
    return pd.DataFrame({"status": ["PLACEHOLDER — human data not yet integrated"]})


# ══════════════════════════════════════════════════════════════════════════════
#  Table 11: Matched Ablation Contrasts  (Plan §8.2)
#  Compare v1 experiments to matched main experiments
# ══════════════════════════════════════════════════════════════════════════════

def build_matched_ablation_contrasts(
    bundle: ExtractedBundle, metrics: MetricsBundle
) -> pd.DataFrame:
    """Compare v1 mechanism experiments to matched baseline conditions.

    Also reports circle-1 baseline differences to assess pre-treatment
    comparability. If circle-1 already shows large differences between
    ablation and full conditions, results cannot be attributed solely
    to the intervention mechanism.
    """
    if bundle.learning_decisions.empty:
        return pd.DataFrame()

    df = bundle.learning_decisions.copy()

    # Filter: GPT-4o MoRE experiments only
    gpt4o_more = df[df["run_id"].str.contains("gpt4o_more|v1_", na=False)].copy()
    if gpt4o_more.empty:
        return pd.DataFrame()

    comparisons = []

    # A) Overall means per metric (existing logic)
    for metric in ["score_mean_logged", "x_self", "allocation_sum"]:
        if metric not in gpt4o_more.columns:
            continue
        for (run_id,), grp in gpt4o_more.groupby(["run_id"]):
            comparisons.append({
                "comparison_type": "overall_mean",
                "run_id": run_id,
                "metric": metric,
                "mean": float(grp[metric].mean()),
                "std": float(grp[metric].std()) if len(grp) > 1 else 0.0,
                "n": len(grp),
                "note": "",
            })

    # B) Circle-1 baseline comparison (NEW)
    circle1 = gpt4o_more[gpt4o_more["macro_cycle"] == 1].copy()
    if not circle1.empty:
        full_run_id = "gpt4o_more"
        for metric in ["score_mean_logged", "x_self", "allocation_sum"]:
            if metric not in circle1.columns:
                continue
            # Get full-condition baseline at circle 1
            full_c1 = circle1[circle1["run_id"] == full_run_id]
            if full_c1.empty:
                continue
            full_mean = float(full_c1[metric].mean())

            for (run_id,), grp in circle1.groupby(["run_id"]):
                if run_id == full_run_id:
                    # The full condition IS the baseline
                    comparisons.append({
                        "comparison_type": "circle1_baseline",
                        "run_id": run_id,
                        "metric": metric,
                        "mean": full_mean,
                        "std": float(full_c1[metric].std()) if len(full_c1) > 1 else 0.0,
                        "n": len(full_c1),
                        "note": "Full condition circle-1 baseline",
                    })
                else:
                    # Ablation condition — compare to full
                    ablation_mean = float(grp[metric].mean())
                    diff = ablation_mean - full_mean
                    comparisons.append({
                        "comparison_type": "circle1_baseline",
                        "run_id": run_id,
                        "metric": metric,
                        "mean": ablation_mean,
                        "std": float(grp[metric].std()) if len(grp) > 1 else 0.0,
                        "n": len(grp),
                        "note": f"Diff from full baseline: {diff:.2f}. Circle-1 differences indicate pre-treatment prompt effect, not intervention effect.",
                    })

    return pd.DataFrame(comparisons)


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _write(df: pd.DataFrame, output_dir: Path, name: str) -> None:
    """Write a DataFrame to the summary tables directory."""
    tbl_dir = output_dir / "06_summary_tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    path = tbl_dir / f"{name}.csv"
    write_csv(path, df.to_dict("records") if not df.empty else [])
    print(f"  {name}: {len(df)} rows → {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def build_all_summary_tables(
    bundle: ExtractedBundle,
    metrics: MetricsBundle,
    output_dir: Path,
) -> dict:
    """Build and write all 11 summary tables."""
    tables = {}

    # T1: Data audit summary
    tables["data_audit_summary"] = build_data_audit_summary(output_dir)

    # T2: Learning step metrics
    step = build_learning_step_metrics(bundle.learning_decisions)
    tables["learning_step_metrics"] = step
    _write(step, output_dir, "02_learning_step_metrics")

    # T3: Learning early/middle/late summary
    blocks = build_learning_block_summary(step) if not step.empty else pd.DataFrame()
    tables["learning_early_middle_late_summary"] = blocks
    _write(blocks, output_dir, "03_learning_early_middle_late_summary")

    # T4: Learning feedback response
    feedback = build_learning_feedback_response(metrics.learning_penalty_events)
    tables["learning_feedback_response"] = feedback
    _write(feedback, output_dir, "04_learning_feedback_response")

    # T5: Negotiation stage metrics
    stage = build_negotiation_stage_metrics(
        bundle.negotiation_allocations, bundle.negotiation_episodes
    )
    tables["negotiation_stage_metrics"] = stage
    _write(stage, output_dir, "05_negotiation_stage_metrics")

    # T6: Negotiation transition metrics
    trans = build_negotiation_transition_metrics(metrics.negotiation_metrics)
    tables["negotiation_transition_metrics"] = trans
    _write(trans, output_dir, "06_negotiation_transition_metrics")

    # T7: Negotiation recipient response
    recip = build_negotiation_recipient_response(
        bundle.negotiation_allocations, bundle.negotiation_scores,
        bundle.negotiation_episodes
    )
    tables["negotiation_recipient_response"] = recip
    _write(recip, output_dir, "07_negotiation_recipient_response")

    # T8: Profile signature & convergence
    sigs, conv = build_profile_signature(step)
    tables["profile_signature"] = sigs
    tables["profile_convergence"] = conv
    _write(sigs, output_dir, "08a_profile_signature")
    _write(conv, output_dir, "08b_profile_convergence")

    # T9: Backbone × harness contrasts
    contrasts = build_backbone_harness_contrasts(stage, blocks)
    tables["backbone_harness_contrasts"] = contrasts
    _write(contrasts, output_dir, "09_backbone_harness_contrasts")

    # T10: Human calibration (placeholder)
    human = build_human_calibration(output_dir)
    tables["human_calibration"] = human
    _write(human, output_dir, "10_human_calibration")

    # T11: Matched ablation contrasts
    ablation = build_matched_ablation_contrasts(bundle, metrics)
    tables["matched_ablation_contrasts"] = ablation
    _write(ablation, output_dir, "11_matched_ablation_contrasts")

    return tables
