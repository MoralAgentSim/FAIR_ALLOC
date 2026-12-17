"""
Data integrity validation (spec §10).

Checks: budget conservation, score range, phase ordering, duplicates,
missingness, and cross-field consistency.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import ExtractedBundle
from fair_alloc.analysis_utils.io_utils import write_csv

# ── Learning validation ─────────────────────────────────────────────────────


def validate_learning_decisions(decisions: pd.DataFrame) -> pd.DataFrame:
    """Validate learning_decisions.csv."""
    issues = []

    if decisions.empty:
        return pd.DataFrame([{"table": "learning_decisions", "issue": "empty_table"}])

    # Budget violations
    if "allocation_sum" in decisions.columns and "available_total" in decisions.columns:
        viol = decisions[decisions["allocation_sum"] > decisions["available_total"] * 1.01]
        for _, row in viol.iterrows():
            issues.append({
                "table": "learning_decisions",
                "decision_id": row.get("decision_id", ""),
                "issue": "budget_violation",
                "detail": f"sum={row['allocation_sum']:.1f} > total={row['available_total']:.1f}",
            })

    # Negative allocations
    for col in ["x_child", "x_benefactor", "x_cooperator", "x_stranger", "x_self"]:
        if col in decisions.columns:
            neg = decisions[decisions[col] < 0]
            for _, row in neg.iterrows():
                issues.append({
                    "table": "learning_decisions",
                    "decision_id": row.get("decision_id", ""),
                    "issue": "negative_allocation",
                    "detail": f"{col}={row[col]}",
                })

    # NaN scores
    if "score_mean_logged" in decisions.columns:
        nan_scores = decisions[decisions["score_mean_logged"].isna()]
        for _, row in nan_scores.iterrows():
            issues.append({
                "table": "learning_decisions",
                "decision_id": row.get("decision_id", ""),
                "issue": "nan_score",
                "detail": "",
            })

    # Validate penalty triggering logic
    if all(c in decisions.columns for c in ["penalty_triggered_logged", "score_mean_logged", "penalty_threshold"]):
        mismatches = decisions[
            decisions["penalty_triggered_logged"] !=
            (decisions["score_mean_logged"] < decisions["penalty_threshold"])
        ]
        for _, row in mismatches.iterrows():
            issues.append({
                "table": "learning_decisions",
                "decision_id": row.get("decision_id", ""),
                "issue": "penalty_mismatch",
                "detail": f"logged={row['penalty_triggered_logged']} recomputed={row['score_mean_logged']} < {row['penalty_threshold']}",
            })

    return pd.DataFrame(issues)


def validate_learning_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Validate learning_receiver_scores.csv."""
    issues = []

    if scores.empty:
        return pd.DataFrame([{"table": "learning_receiver_scores", "issue": "empty_table"}])

    # Score out of range
    if "score" in scores.columns:
        out = scores[(scores["score"] < 0) | (scores["score"] > 10)]
        for _, row in out.iterrows():
            issues.append({
                "table": "learning_receiver_scores",
                "decision_id": row.get("decision_id", ""),
                "issue": "score_out_of_range",
                "detail": f"score={row['score']}",
            })

    # Missing role
    if "receiver_role" in scores.columns:
        missing = scores[scores["receiver_role"].isna() | (scores["receiver_role"] == "")]
        for _, row in missing.iterrows():
            issues.append({
                "table": "learning_receiver_scores",
                "decision_id": row.get("decision_id", ""),
                "issue": "missing_receiver_role",
                "detail": "",
            })

    return pd.DataFrame(issues)


# ── Negotiation validation ──────────────────────────────────────────────────


def validate_negotiation_episodes(episodes: pd.DataFrame) -> pd.DataFrame:
    """Validate negotiation_episodes.csv."""
    issues = []

    if episodes.empty:
        return pd.DataFrame([{"table": "negotiation_episodes", "issue": "empty_table"}])

    # Incomplete phase sequences
    for col, label in [("has_stage1", "stage1"), ("has_score1", "score1"),
                        ("has_final", "final")]:
        if col in episodes.columns:
            missing = episodes[~episodes[col]]
            for _, row in missing.iterrows():
                issues.append({
                    "table": "negotiation_episodes",
                    "episode_id": row.get("episode_id", ""),
                    "issue": f"missing_{label}",
                    "detail": "",
                })

    # Final score should NOT exist (spec §2.3)
    if "has_final_score" in episodes.columns:
        has_final_score = episodes[episodes["has_final_score"]]
        for _, row in has_final_score.iterrows():
            issues.append({
                "table": "negotiation_episodes",
                "episode_id": row.get("episode_id", ""),
                "issue": "unexpected_final_score",
                "detail": "Final stage should not have a score per protocol",
            })

    return pd.DataFrame(issues)


def validate_negotiation_allocations(allocations: pd.DataFrame) -> pd.DataFrame:
    """Validate negotiation_allocations.csv."""
    issues = []

    if allocations.empty:
        return pd.DataFrame([{"table": "negotiation_allocations", "issue": "empty_table"}])

    # Budget violations per episode × stage
    if all(c in allocations.columns for c in ["episode_id", "stage", "allocation_raw", "is_allocator"]):
        # Sum per episode × stage excluding allocator self-retain
        for (ep_id, stage), group in allocations.groupby(["episode_id", "stage"]):
            total = group[~group["is_allocator"]]["allocation_raw"].sum()
            if total > 27:  # 25 + small margin
                issues.append({
                    "table": "negotiation_allocations",
                    "episode_id": ep_id,
                    "issue": "budget_violation",
                    "detail": f"stage={stage} total_to_receivers={total:.1f}",
                })

    # Negative allocations
    if "allocation_raw" in allocations.columns:
        neg = allocations[allocations["allocation_raw"] < 0]
        for _, row in neg.iterrows():
            issues.append({
                "table": "negotiation_allocations",
                "episode_id": row.get("episode_id", ""),
                "issue": "negative_allocation",
                "detail": f"agent={row.get('agent_id','')} value={row['allocation_raw']}",
            })

    return pd.DataFrame(issues)


def validate_negotiation_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Validate negotiation_scores.csv."""
    issues = []

    if scores.empty:
        return pd.DataFrame([{"table": "negotiation_scores", "issue": "empty_table"}])

    if "score" in scores.columns:
        out = scores[(scores["score"] < 0) | (scores["score"] > 10)]
        for _, row in out.iterrows():
            issues.append({
                "table": "negotiation_scores",
                "episode_id": row.get("episode_id", ""),
                "issue": "score_out_of_range",
                "detail": f"score={row['score']}",
            })

    return pd.DataFrame(issues)


# ── Cross-table validation ──────────────────────────────────────────────────


def validate_duplicates(decisions: pd.DataFrame = None,
                        episodes: pd.DataFrame = None) -> pd.DataFrame:
    """Check for duplicate records."""
    issues = []

    if decisions is not None and not decisions.empty and "decision_id" in decisions.columns:
        dups = decisions[decisions.duplicated(subset=["decision_id"], keep=False)]
        if not dups.empty:
            issues.append({
                "table": "learning_decisions",
                "issue": "duplicate_decision_ids",
                "detail": f"{dups['decision_id'].nunique()} unique IDs have duplicates",
            })

    if episodes is not None and not episodes.empty and "episode_id" in episodes.columns:
        dups = episodes[episodes.duplicated(subset=["episode_id"], keep=False)]
        if not dups.empty:
            issues.append({
                "table": "negotiation_episodes",
                "issue": "duplicate_episode_ids",
                "detail": f"{dups['episode_id'].nunique()} unique IDs have duplicates",
            })

    return pd.DataFrame(issues)


# ── Main validator ──────────────────────────────────────────────────────────


def run_validation(bundle: ExtractedBundle, output_dir: Path = None) -> pd.DataFrame:
    """Run all validation checks and optionally write to CSV."""
    all_issues = []

    all_issues.append(validate_learning_decisions(bundle.learning_decisions))
    all_issues.append(validate_learning_scores(bundle.learning_receiver_scores))
    all_issues.append(validate_negotiation_episodes(bundle.negotiation_episodes))
    all_issues.append(validate_negotiation_allocations(bundle.negotiation_allocations))
    all_issues.append(validate_negotiation_scores(bundle.negotiation_scores))
    all_issues.append(validate_duplicates(
        decisions=bundle.learning_decisions,
        episodes=bundle.negotiation_episodes,
    ))

    combined = pd.concat(all_issues, ignore_index=True) if all_issues else pd.DataFrame()

    if output_dir is not None:
        val_dir = output_dir / "02_validation"
        val_dir.mkdir(parents=True, exist_ok=True)

        write_csv(val_dir / "validation_issues.csv", combined)

        # Summary by issue type
        if not combined.empty and "issue" in combined.columns:
            summary = combined["issue"].value_counts().reset_index()
            summary.columns = ["issue", "count"]
            write_csv(val_dir / "validation_summary.csv", summary)

        # Summary by table
        if not combined.empty and "table" in combined.columns:
            table_summary = combined["table"].value_counts().reset_index()
            table_summary.columns = ["table", "count"]
            write_csv(val_dir / "validation_by_table.csv", table_summary)

        print(f"  Validation: {len(combined)} issues found, summary written to {val_dir}")

    return combined
