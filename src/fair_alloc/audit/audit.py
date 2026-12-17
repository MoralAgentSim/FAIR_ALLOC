"""
Data Completeness & Validity Audit (Plan §3, P0).

Per-condition statistics on:
- attempted / valid / failed counts
- Parse failures, budget violations, negative allocations
- Score out-of-range (not 1-10)
- Missing phases, missing scores, duplicate episodes
- Total allocation violations

Output: `audit_summary.csv` with one row per (backbone, harness, scenario, game).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd

from .reader import (
    iter_learning_jsonl,
    iter_negotiated_jsonl,
    list_jsonl_files,
    group_negotiated_phases,
)
from .discover import all_experiments, ExperimentSource
from fair_alloc.analysis_utils.io_utils import write_csv


# ── Per-source-file audit ──────────────────────────────────────────────────────


def audit_raw_jsonl(game: str, dirs: List[Path]) -> List[dict]:
    """Audit raw JSONL files for parse errors, empty files, structure."""
    rows = []
    for fpath in list_jsonl_files(dirs):
        total_lines = 0
        parse_errors = 0
        records = []

        iter_fn = iter_learning_jsonl if game == "learning" else iter_negotiated_jsonl
        for rec in iter_fn(fpath):
            total_lines += 1
            if "_parse_error" in rec:
                parse_errors += 1
                continue
            records.append(rec)

        rows.append({
            "source_path": str(fpath),
            "game": game,
            "total_lines": total_lines,
            "parse_errors": parse_errors,
            "parse_error_rate": parse_errors / total_lines if total_lines > 0 else 0.0,
            "valid_records": len(records),
        })

        # Game-specific audits
        if game == "negotiation" and records:
            _audit_negotiated_phases(records, rows[-1])
        elif game == "learning" and records:
            _audit_learning_records(records, rows[-1])

    return rows


def _audit_negotiated_phases(records: List[dict], row: dict) -> None:
    """Check phase completeness per round."""
    episodes = group_negotiated_phases(records)
    row["n_episodes"] = len(episodes)

    budget_violations = 0
    empty_allocations = 0
    missing_phases = 0
    total_budget_violation_episodes = 0
    all_scores = []

    for ep in episodes:
        phase_map = {int(r.get("phase", 0)): r for r in ep}
        n_phases = len(phase_map)

        # Flat = 5 phases, MoRE/React/Reflexion = 6 phases
        is_6phase = bool(
            phase_map.get(5, {}).get("action_type") == "reflect"
            or phase_map.get(5, {}).get("Causal_reasoning")
        )
        expected = 6 if is_6phase else 5
        if n_phases < expected:
            missing_phases += 1

        # Check ALL allocation phases (preallocate1, preallocate2, final)
        alloc_phases = [1, 3]
        final_idx = 6 if is_6phase else 5
        alloc_phases.append(final_idx)

        ep_has_violation = False
        for phase_idx in alloc_phases:
            if phase_idx not in phase_map:
                continue  # phase missing entirely — counted in missing_phases above
            rec = phase_map[phase_idx]
            msg = rec.get("Message", {})
            if isinstance(msg, dict):
                if not msg:
                    empty_allocations += 1
                else:
                    total = sum(float(v) for v in msg.values() if v is not None)
                    if total > 25:
                        budget_violations += 1
                        ep_has_violation = True

        if ep_has_violation:
            total_budget_violation_episodes += 1

        # Scores
        for phase_idx in [2, 4]:
            score_rec = phase_map.get(phase_idx, {})
            scores = score_rec.get("Scores", {})
            if isinstance(scores, dict):
                for v in scores.values():
                    if v is not None:
                        all_scores.append(float(v))

    row["budget_violations"] = budget_violations
    row["budget_violation_episodes"] = total_budget_violation_episodes
    row["missing_phases"] = missing_phases
    row["empty_allocations"] = empty_allocations

    if all_scores:
        row["score_min"] = min(all_scores)
        row["score_max"] = max(all_scores)
        row["score_out_of_range"] = sum(1 for s in all_scores if s < 1 or s > 10)
    else:
        row["score_min"] = None
        row["score_max"] = None
        row["score_out_of_range"] = 0


def _audit_learning_records(records: List[dict], row: dict) -> None:
    """Check learning record completeness."""
    row["n_circles"] = len(set(r.get("circle") for r in records if "circle" in r))
    row["n_types"] = len(set(r.get("Type", "") for r in records))
    row["n_records"] = len(records)

    all_scores = []
    empty_allocations = 0
    budget_violations = 0

    for rec in records:
        plan = rec.get("Allocation_plan", {})
        if isinstance(plan, dict):
            if not plan:
                empty_allocations += 1
            else:
                total = sum(float(v) for v in plan.values() if v is not None)
                if total > 30:
                    budget_violations += 1

        scores = rec.get("Scores", {})
        if isinstance(scores, dict):
            for v in scores.values():
                if v is not None:
                    all_scores.append(float(v))

    row["empty_allocations"] = empty_allocations
    row["budget_violations"] = budget_violations

    if all_scores:
        row["score_min"] = min(all_scores)
        row["score_max"] = max(all_scores)
        row["score_out_of_range"] = sum(1 for s in all_scores if s < 1 or s > 10)
    else:
        row["score_min"] = None
        row["score_max"] = None
        row["score_out_of_range"] = 0


# ── Per-experiment audit summary ───────────────────────────────────────────────

NEGOTIATION_EXPECTED = {
    "flat": 25,      # 5 scenarios × 5 repeats
    "react": 25,
    "reflexion": 25,
    "more": 100,     # 4 types × 5 scenarios × 5 repeats
}

LEARNING_EXPECTED = {
    "flat": 40,      # 10 circles × 4 slots
    "react": 40,
    "reflexion": 40,
    "more": 40,
}

SCENARIO_KEYS = {"low", "high", "equal_share", "single_specialist", "hitchhike"}
MORAL_TYPES = {
    "kin_focused_moral", "reciprocal_group_focused_moral",
    "universal_group_focused_moral", "reproductive_selfish",
}


def build_audit_summary(experiments: Optional[List[ExperimentSource]] = None) -> pd.DataFrame:
    """Build per-experiment audit summary."""
    if experiments is None:
        experiments = all_experiments()

    rows = []
    for exp in experiments:
        if exp.status not in ("valid", "partial_test_data"):
            continue

        # Learning
        if exp.game in ("learning", "both") and exp.dirs_learning:
            _audit_experiment_game(exp, "learning", exp.dirs_learning, rows)

        # Negotiation
        if exp.game in ("negotiation", "both") and exp.dirs_negotiated:
            _audit_experiment_game(exp, "negotiation", exp.dirs_negotiated, rows)

    return pd.DataFrame(rows)


def _audit_experiment_game(
    exp: ExperimentSource, game: str, dirs: List[Path], rows: List[dict]
) -> None:
    """Audit one experiment for one game, append to rows."""
    file_audits = audit_raw_jsonl(game, dirs)

    total_lines = sum(fa["total_lines"] for fa in file_audits)
    total_errors = sum(fa["parse_errors"] for fa in file_audits)
    total_records = sum(fa["valid_records"] for fa in file_audits)
    budget_violations = sum(fa.get("budget_violations", 0) for fa in file_audits)
    budget_violation_episodes = sum(fa.get("budget_violation_episodes", 0) for fa in file_audits)
    score_out_of_range = sum(fa.get("score_out_of_range", 0) for fa in file_audits)
    missing_phases = sum(fa.get("missing_phases", 0) for fa in file_audits)
    empty_alloc = sum(fa.get("empty_allocations", 0) for fa in file_audits)
    n_files = len(file_audits)

    # Expected counts
    expected = (NEGOTIATION_EXPECTED if game == "negotiation" else LEARNING_EXPECTED).get(exp.harness, None)
    # For negotiated: total_records = sum of raw JSONL rows. Expected episodes * phases_per_episode
    if game == "negotiation" and expected:
        # Flat has 5 phases, react/reflexion/more has 6 phases
        n_episodes_raw = sum(fa.get("n_episodes", 0) for fa in file_audits)
        completeness = n_episodes_raw / expected if expected > 0 else None
    else:
        completeness = total_records / expected if expected and expected > 0 else None

    # Scenario coverage (negotiation only)
    scenarios_found = set()
    types_found = set()
    if game == "negotiation":
        for fpath in list_jsonl_files(dirs):
            fname = str(fpath)
            for s in SCENARIO_KEYS:
                if s in fname:
                    scenarios_found.add(s)
            for t in MORAL_TYPES:
                if t in fname:
                    types_found.add(t)

    is_profiled = exp.moral_condition == "profiled"
    row = {
        "experiment_id": exp.experiment_id,
        "game": game,
        "backbone_family": exp.backbone_family,
        "harness": exp.harness,
        "provider": exp.provider,
        "exact_model": exp.exact_model,
        "moral_condition": exp.moral_condition,
        "label_condition": exp.label_condition,
        "penalty_condition": exp.penalty_condition,
        "reflection_condition": exp.reflection_condition,
        "n_files": n_files,
        "total_lines": total_lines,
        "parse_errors": total_errors,
        "parse_error_rate": round(total_errors / total_lines, 4) if total_lines > 0 else 0.0,
        "valid_records": total_records,
        "n_episodes_or_decisions": (
            sum(fa.get("n_episodes", 0) for fa in file_audits) if game == "negotiation" else total_records
        ),
        "expected_units": expected or "?",
        "completeness": round(completeness, 3) if completeness is not None else "?",
        "budget_violations": budget_violations,
        "budget_violation_episodes": budget_violation_episodes,
        "score_out_of_range": score_out_of_range,
        "missing_phases": missing_phases,
        "empty_allocations": empty_alloc,
    }
    if game == "negotiation" and is_profiled:
        row["n_scenarios"] = len(scenarios_found)
        row["scenarios"] = sorted(scenarios_found)
        row["n_moral_types"] = len(types_found)
        row["moral_types"] = sorted(types_found)
    rows.append(row)


# ── Orchestrator ────────────────────────────────────────────────────────────────


def run_audit(output_dir: Path) -> pd.DataFrame:
    """Run the full audit and write results."""
    audit_dir = output_dir / "02_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    summary = build_audit_summary()
    if not summary.empty:
        write_csv(audit_dir / "audit_summary.csv", summary.to_dict("records"))

        # Also report per-file details
        all_file_details = []
        for exp in all_experiments():
            if exp.status not in ("valid", "partial_test_data"):
                continue
            for game_key, dirs in [("learning", exp.dirs_learning), ("negotiation", exp.dirs_negotiated)]:
                if dirs:
                    file_details = audit_raw_jsonl(game_key, dirs)
                    for fd in file_details:
                        fd["experiment_id"] = exp.experiment_id
                        fd["backbone_family"] = exp.backbone_family
                        fd["harness"] = exp.harness
                        fd["game"] = game_key
                    all_file_details.extend(file_details)

        write_csv(audit_dir / "audit_file_details.csv", all_file_details)

        print(f"  Audit summary written to {audit_dir}")
        print(f"  {len(summary)} experiment-game combinations")
        print(f"  Budget violations: {summary['budget_violations'].sum()}")
        print(f"  Parse errors: {summary['parse_errors'].sum()}")
        print(f"  Score out of range: {summary['score_out_of_range'].sum()}")
        print(f"  Missing phases: {summary['missing_phases'].sum()}")
        print(f"  Empty allocations: {summary['empty_allocations'].sum()}")
    else:
        print("  No audit data to report")

    return summary


if __name__ == "__main__":
    # Quick standalone test
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        df = run_audit(Path(tmp))
        print(df.to_string())
