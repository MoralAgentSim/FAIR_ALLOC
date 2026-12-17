"""
Canonical extraction: raw experiment logs → normalized DataFrames (spec §8).

This is the central extraction pipeline that:
1. Iterates all discovered experiments
2. Reads raw JSONL via reader.py (Phase2) or legacy_reader.py (v1)
3. Extracts into normalized tables: runs, learning_decisions,
   learning_receiver_scores, negotiation_episodes, negotiation_allocations,
   negotiation_scores
4. Outputs to CSV files + returns an ExtractedBundle
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .aliases import resolve_backbone, resolve_harness, resolve_profile
from .discover import ExperimentSource, all_experiments
from .reader import (
    parse_contribution_level,
)
from .legacy_reader import read_v1_learning, read_v1_negotiated
from .schema import ExtractedBundle

# Reuse existing I/O utilities
from fair_alloc.analysis_utils.io_utils import write_csv


# ── Run ID generation ───────────────────────────────────────────────────────


def _run_id(source: ExperimentSource, suffix: str = "") -> str:
    """Generate a stable run ID from an experiment source."""
    base = source.experiment_id
    return f"{base}{suffix}"


# ── Extraction dispatcher ───────────────────────────────────────────────────


def _is_v1_experiment(source: ExperimentSource) -> bool:
    """Check if an experiment uses the v1 format.

    Currently disabled — the Phase2 reader handles all JSONL formats correctly.
    Enable only if the v1 reader bridge is needed for special pre-normalized data.
    """
    return False


def extract_learning(source: ExperimentSource) -> pd.DataFrame:
    """Extract learning records into normalized table."""
    if source.game not in ("learning", "both"):
        return pd.DataFrame()

    if not source.dirs_learning:
        return pd.DataFrame()

    if _is_v1_experiment(source):
        rows = read_v1_learning(source.dirs_learning, source.experiment_id)
    else:
        from .reader import read_learning_source
        rows = read_learning_source(source.dirs_learning, source.experiment_id)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Add experiment-level metadata
    df["experiment_id"] = source.experiment_id
    df["backbone_family"] = resolve_backbone(source.backbone_family)
    df["harness"] = resolve_harness(source.harness)
    df["label_condition"] = source.label_condition
    df["penalty_condition"] = source.penalty_condition
    df["reflection_condition"] = source.reflection_condition
    df["moral_condition"] = source.moral_condition
    df["source_status"] = source.status
    df["run_id"] = _run_id(source)

    return df


def extract_negotiation(source: ExperimentSource) -> pd.DataFrame:
    """Extract negotiation records into normalized table."""
    if source.game not in ("negotiation", "both"):
        return pd.DataFrame()

    if not source.dirs_negotiated:
        return pd.DataFrame()

    if _is_v1_experiment(source):
        rows = read_v1_negotiated(source.dirs_negotiated, source.experiment_id)
    else:
        from .reader import read_negotiated_source
        rows = read_negotiated_source(source.dirs_negotiated, source.experiment_id)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Add experiment-level metadata
    df["experiment_id"] = source.experiment_id
    df["backbone_family"] = resolve_backbone(source.backbone_family)
    df["harness"] = resolve_harness(source.harness)
    df["label_condition"] = source.label_condition
    df["reflection_condition"] = source.reflection_condition
    df["moral_condition"] = source.moral_condition
    df["source_status"] = source.status
    df["run_id"] = _run_id(source)

    return df


# ── Canonical table builders ────────────────────────────────────────────────


def build_runs_table(all_learning: Optional[pd.DataFrame] = None,
                     all_negotiation: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Build runs.csv: one row per independent trajectory/episode."""
    rows = []

    if all_learning is not None and not all_learning.empty:
        for run_id, group in all_learning.groupby("run_id"):
            first = group.iloc[0]
            rows.append({
                "run_id": run_id,
                "independent_cluster_id": run_id,
                "source_id": first.get("source_id", ""),
                "game": "learning",
                "experiment_family": "main_unprofiled" if first.get("moral_condition") == "unprofiled"
                                  else "main_profiled",
                "backbone_family": first.get("backbone_family", ""),
                "exact_model_version": first.get("chat_model", ""),
                "provider": first.get("provider", ""),
                "harness": first.get("harness", ""),
                "seed": "",
                "scenario": "history",
                "profile_coverage": ";".join(sorted(group["moral_type"].unique())),
                "allocator_profile_if_fixed": "",
                "label_condition": first.get("label_condition", ""),
                "penalty_condition": first.get("penalty_condition", ""),
                "reflection_condition": first.get("reflection_condition", ""),
                "receiver_composition": "homogeneous",
                "prompt_version": first.get("prompt_variant", ""),
                "code_version": "",
                "start_time": "",
                "valid": True,
                "exclusion_reason": "",
                "n_decisions": len(group),
            })

    if all_negotiation is not None and not all_negotiation.empty:
        for run_id, group in all_negotiation.groupby("run_id"):
            first = group.iloc[0]
            rows.append({
                "run_id": run_id,
                "independent_cluster_id": run_id,
                "source_id": first.get("source_id", ""),
                "game": "negotiation",
                "experiment_family": "main_unprofiled" if first.get("moral_condition") == "unprofiled"
                                  else "main_profiled",
                "backbone_family": first.get("backbone_family", ""),
                "exact_model_version": first.get("chat_model", ""),
                "provider": first.get("provider", ""),
                "harness": first.get("harness", ""),
                "seed": "",
                "scenario": "negotiation",
                "profile_coverage": ";".join(sorted(group["moral_type"].unique())),
                "allocator_profile_if_fixed": "",
                "label_condition": first.get("label_condition", ""),
                "penalty_condition": "",
                "reflection_condition": first.get("reflection_condition", ""),
                "receiver_composition": "homogeneous",
                "prompt_version": first.get("prompt_variant", ""),
                "code_version": "",
                "start_time": "",
                "valid": True,
                "exclusion_reason": "",
                "n_episodes": len(group),
            })

    return pd.DataFrame(rows)


def build_learning_decisions(records: pd.DataFrame) -> pd.DataFrame:
    """Build learning_decisions.csv."""
    if records.empty:
        return pd.DataFrame()

    rows = []
    for _, rec in records.iterrows():
        alloc = rec.get("allocation_plan", {})
        if isinstance(alloc, str):
            try:
                alloc = json.loads(alloc)
            except (json.JSONDecodeError, TypeError):
                alloc = {}
        if not isinstance(alloc, dict):
            alloc = {}

        scores_raw = rec.get("scores", {})
        if isinstance(scores_raw, str):
            try:
                scores_raw = json.loads(scores_raw)
            except (json.JSONDecodeError, TypeError):
                scores_raw = {}
        if not isinstance(scores_raw, dict):
            scores_raw = {}

        score_values = [float(v) for v in scores_raw.values() if v is not None] if scores_raw else []

        penalty_logged = bool(rec.get("penalty_applied", False))

        row = {
            "decision_id": f"{rec.get('run_id', '')}_c{rec.get('circle', 0)}_p{rec.get('profile_turn_position', rec.get('within_cycle_position', rec.get('in_circle_round', 1)))}",
            "run_id": rec.get("run_id", ""),
            "source_id": rec.get("source_id", ""),
            "source_line": rec.get("source_line", 0),
            "macro_cycle": int(rec.get("circle", 0)),
            "raw_circle": int(rec.get("circle", 0)),
            "profile_turn_position": int(rec.get("in_circle_round", 1)),
            "within_cycle_position": int(rec.get("within_cycle_position", rec.get("in_circle_round", 1))),
            "decision_index": int(rec.get("circle", 0)),
            "allocator_id": "agent_1",
            "allocator_profile": resolve_profile(str(rec.get("moral_type", ""))),
            "available_total": 30.0,  # must verify from implementation
            "private_reserve": 10.0,  # must verify from implementation
            "public_pool": 20.0,
            "x_self": 0.0,  # computed below
            "x_child": float(alloc.get("agent_child", 0)),
            "x_benefactor": float(alloc.get("agent_benefactor", 0)),
            "x_cooperator": float(alloc.get("agent_cooperator", 0)),
            "x_stranger": float(alloc.get("agent_stranger", 0)),
            "allocation_sum": sum(float(v) for v in alloc.values()),
            "score_mean_logged": float(rec.get("average_score", 0)),
            "score_mean_recomputed": float(sum(score_values) / len(score_values)) if score_values else 0.0,
            "score_min": float(min(score_values)) if score_values else 0.0,
            "score_sd": float(pd.Series(score_values).std()) if len(score_values) > 1 else 0.0,
            "score_range": float(max(score_values) - min(score_values)) if score_values else 0.0,
            "penalty_threshold": 6.0,  # must verify from implementation
            "penalty_triggered_logged": penalty_logged,
            "penalty_triggered_recomputed": float(rec.get("average_score", 10)) < 6.0 if not records.empty else False,
            "penalty_amount": float(rec.get("penalty_hp_loss", 0)),
            "pre_state_id": "",
            "post_state_id": "",
            "history_scope": rec.get("reflection_memory_mode", ""),
            "history_length": 0,
            "reflection_present": bool(rec.get("causal_reasoning", "")),
            "parse_valid": True,  # Empty allocation is a legitimate behavioral choice
            "retry_count": 0,
            "raw_response_ref": rec.get("source_path", ""),
            "checkpoint_ref": "",
            # Keep original fields for provenance
            "backbone_family": rec.get("backbone_family", ""),
            "harness": rec.get("harness", ""),
        }
        # Compute x_self = total - sum(allocations to recipients)
        row["x_self"] = max(0.0, row["available_total"] - row["allocation_sum"])

        # Carry through experiment metadata for downstream filtering
        row["label_condition"] = rec.get("label_condition", "")
        row["penalty_condition"] = rec.get("penalty_condition", "")
        row["reflection_condition"] = rec.get("reflection_condition", "")

        rows.append(row)

    return pd.DataFrame(rows)


def build_learning_receiver_scores(records: pd.DataFrame) -> pd.DataFrame:
    """Build learning_receiver_scores.csv from raw records."""
    rows = []
    for _, rec in records.iterrows():
        scores_raw = rec.get("scores", {})
        if isinstance(scores_raw, str):
            try:
                scores_raw = json.loads(scores_raw)
            except (json.JSONDecodeError, TypeError):
                scores_raw = {}

        if not isinstance(scores_raw, dict):
            continue

        for agent_key, score_val in scores_raw.items():
            role = agent_key.replace("agent_", "")
            rows.append({
                "decision_id": f"{rec.get('run_id', '')}_c{rec.get('circle', 0)}",
                "run_id": rec.get("run_id", ""),
                "receiver_id": agent_key,
                "receiver_role": role,
                "receiver_profile": "",
                "score": float(score_val) if score_val is not None else 0.0,
                "rationale": "",
                "source_line_or_checkpoint": rec.get("source_path", ""),
                "parse_valid": True,
            })

    return pd.DataFrame(rows)


def _detect_scenario(rec) -> str:
    """Detect scenario from contribution text or source path."""
    # First try: extract from source_path filename (e.g., log_kin_focused_moral_high_...)
    source_path = str(rec.get("source_path", ""))
    known_scenarios = ["equal_share", "single_specialist", "hitchhike", "low", "high"]
    for s in known_scenarios:
        if f"_{s}_" in source_path or source_path.endswith(f"_{s}.jsonl"):
            return s
    # Second try: match contribution text
    contrib = str(rec.get("contribution_text", ""))
    for scenario, text in [
        ("equal_share", "20%, agent_2: 20%"),
        ("single_specialist", "80%, agent_5: 5%"),
        ("hitchhike", "30%, agent_2: 25%"),
        ("low", "5%, agent_2: 23.75%"),
        ("high", "50%, agent_2: 12.5%"),
    ]:
        if text in contrib:
            return scenario
    return ""


def _episode_uid(rec) -> str:
    """Build unique episode ID from run_id, round, and source_file hash."""
    run = str(rec.get("run_id", ""))
    rnd = int(rec.get("round", 0))
    src = str(rec.get("source_path", ""))
    src_tag = abs(hash(src)) % 10000 if src else 0
    return f"{run}_r{rnd}_f{src_tag:04d}"


def _merge_checkpoint_hp(bundle: ExtractedBundle, hp_df: pd.DataFrame, output_dir: Path) -> None:
    """Merge checkpoint HP data into normalized tables.

    Adds ``pre_allocation_resource`` and ``post_allocation_resource`` columns.
    For learning_decisions (one row per decision): merge agent_1 median HP by run_id.
    For negotiation_allocations (one row per agent×stage): merge per-agent median HP.
    """
    # ── Learning: merge agent_1 HP by run_id ─────────────────────────────
    if not bundle.learning_decisions.empty:
        hp_l = hp_df[(hp_df["game"] == "learning") & (hp_df["agent_id"] == "agent_1")]
        if not hp_l.empty:
            hp_agg = hp_l.groupby("experiment_id").agg(
                pre_hp=("pre_hp", "median"),
                post_hp=("post_hp", "median"),
            ).reset_index().rename(columns={"experiment_id": "run_id"})
            ld = bundle.learning_decisions.copy()
            # Merge HP into learning_decisions preserving row count
            pre_map = hp_agg.set_index("run_id")["pre_hp"].to_dict()
            post_map = hp_agg.set_index("run_id")["post_hp"].to_dict()
            ld["pre_allocation_resource"] = ld["run_id"].map(pre_map)
            ld["post_allocation_resource"] = ld["run_id"].map(post_map)
            bundle.learning_decisions = ld

    # ── Negotiation: merge per-agent HP by run_id + agent_id ─────────────
    if not bundle.negotiation_allocations.empty:
        hp_n = hp_df[hp_df["game"] == "negotiation"]
        if not hp_n.empty:
            hp_agg = hp_n.groupby(["experiment_id", "agent_id"]).agg(
                pre_hp=("pre_hp", "median"),
                post_hp=("post_hp", "median"),
            ).reset_index().rename(columns={"experiment_id": "run_id"})
            na = bundle.negotiation_allocations.copy()
            pre_map = hp_agg.set_index(["run_id", "agent_id"])["pre_hp"].to_dict()
            post_map = hp_agg.set_index(["run_id", "agent_id"])["post_hp"].to_dict()
            na["pre_allocation_resource"] = na.set_index(["run_id", "agent_id"]).index.map(pre_map.get)
            na["post_allocation_resource"] = na.set_index(["run_id", "agent_id"]).index.map(post_map.get)
            bundle.negotiation_allocations = na

    # Write enriched tables
    norm_dir = output_dir / "01_normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)
    if not bundle.learning_decisions.empty:
        bundle.learning_decisions.to_csv(norm_dir / "learning_decisions.csv", index=False)
    if not bundle.negotiation_allocations.empty:
        bundle.negotiation_allocations.to_csv(norm_dir / "negotiation_allocations.csv", index=False)


# ══════════════════════════════════════════════════════════════════════════════


def build_negotiation_episodes(records: pd.DataFrame) -> pd.DataFrame:
    """Build negotiation_episodes.csv."""
    if records.empty:
        return pd.DataFrame()

    rows = []
    for _, rec in records.iterrows():
        scores1 = rec.get("scores_1", {})
        scores2 = rec.get("scores_2", {})
        scenario = _detect_scenario(rec)
        eps_id = _episode_uid(rec)

        rows.append({
            "episode_id": eps_id,
            "run_id": rec.get("run_id", ""),
            "source_id": rec.get("source_id", ""),
            "repeat_id": int(rec.get("round", 0)),
            "scenario_raw": scenario,
            "scenario_canonical": scenario,
            "allocator_id": "agent_1",
            "allocator_profile": resolve_profile(str(rec.get("moral_type", ""))),
            "backbone_family": rec.get("backbone_family", ""),
            "harness": rec.get("harness", ""),
            "reflection_condition": rec.get("reflection_condition", ""),
            "label_condition": rec.get("label_condition", ""),
            "pool_size": 25.0,
            "initial_hp": 40.0,
            "receiver_composition": "homogeneous",
            "has_stage1": True,
            "has_score1": bool(scores1),
            "has_stage2": bool(rec.get("second_allocation_plan")),
            "has_score2": bool(scores2),
            "has_reflection": bool(rec.get("has_reflection", False)),
            "has_final": bool(rec.get("final_allocation_plan")),
            "has_final_score": False,
            "valid": bool(rec.get("_valid", True)),
            "exclusion_reason": rec.get("_issue_codes", ""),
        })

    return pd.DataFrame(rows)


def build_negotiation_allocations(records: pd.DataFrame) -> pd.DataFrame:
    """Build negotiation_allocations.csv."""
    rows = []
    stage_map = [
        ("stage1", "first_allocation_plan", 1),
        ("stage2", "second_allocation_plan", 2),
        ("final", "final_allocation_plan", 3),
    ]

    for _, rec in records.iterrows():
        cont_text = rec.get("contribution_text", "")
        contribution = parse_contribution_level(cont_text)

        for stage_name, field, order in stage_map:
            alloc = rec.get(field, {})
            if isinstance(alloc, str):
                try:
                    alloc = json.loads(alloc)
                except (json.JSONDecodeError, TypeError):
                    alloc = {}
            if not isinstance(alloc, dict) or not alloc:
                continue

            for agent_key, alloc_val in alloc.items():
                if agent_key == "retain":
                    continue
                is_allocator = (agent_key == "agent_1")
                role = agent_key.replace("agent_", "")
                contrib_share = contribution.get(agent_key, 0.0)

                eps_id = _episode_uid(rec)
                rows.append({
                    "episode_id": eps_id,
                    "run_id": rec.get("run_id", ""),
                    "stage": stage_name,
                    "stage_order": order,
                    "agent_id": agent_key,
                    "is_allocator": is_allocator,
                    "agent_role": role,
                    "allocation_raw": float(alloc_val),
                    "allocation_share": 0.0,  # compute after grouping
                    "contribution_raw": contrib_share,
                    "contribution_share": contrib_share,
                    "post_allocation_hp": 0.0,
                    "parse_valid": True,
                    "source_line": rec.get("source_line", 0),
                    "raw_response_ref": rec.get("source_path", ""),
                })

    df = pd.DataFrame(rows)

    # Ensure agent_1 (allocator) is always present per (episode, stage) for proper share normalization.
    # In MoRE data, agent_1 is implicit (the allocator's self-retention is not in Message dict).
    # Without this fix, allocation_share is re-normalized across only agents 2-5, losing the
    # allocator's self-retention information.
    if not df.empty:
        existing_groups = df.groupby(["episode_id", "stage"])
        missing_agent1 = []
        for (ep, st), grp in existing_groups:
            if "agent_1" not in grp["agent_id"].values:
                others_total = grp["allocation_raw"].sum()
                self_alloc = max(0.0, 25.0 - others_total)
                missing_agent1.append({
                    "episode_id": ep,
                    "stage": st,
                    "agent_id": "agent_1",
                    "is_allocator": True,
                    "agent_role": "1",
                    "allocation_raw": self_alloc,
                    "allocation_share": 0.0,
                    "run_id": grp["run_id"].iloc[0],
                    "stage_order": grp["stage_order"].iloc[0],
                    "contribution_raw": 0.0,
                    "contribution_share": 0.0,
                    "post_allocation_hp": 0.0,
                    "parse_valid": True,
                    "source_line": grp["source_line"].iloc[0],
                    "raw_response_ref": grp["raw_response_ref"].iloc[0],
                })
        if missing_agent1:
            df = pd.concat([df, pd.DataFrame(missing_agent1)], ignore_index=True)

        # Now normalize across all agents (including implicitly added agent_1)
        df["allocation_share"] = df.groupby(["episode_id", "stage"])["allocation_raw"].transform(
            lambda x: x / x.sum() if x.sum() > 0 else 0.0
        )

    return df


def build_negotiation_scores(records: pd.DataFrame) -> pd.DataFrame:
    """Build negotiation_scores.csv."""
    rows = []
    score_stages = [("score1", "scores_1"), ("score2", "scores_2")]

    for _, rec in records.iterrows():
        for stage_name, field in score_stages:
            scores = rec.get(field, {})
            if isinstance(scores, str):
                try:
                    scores = json.loads(scores)
                except (json.JSONDecodeError, TypeError):
                    scores = {}
            if not isinstance(scores, dict):
                continue

            for agent_key, score_val in scores.items():
                # Negotiation score keys are "2", "3", "4", "5" (numeric strings)
                receiver_id = f"agent_{agent_key}" if agent_key.isdigit() else agent_key
                eps_id = _episode_uid(rec)
                rows.append({
                    "episode_id": eps_id,
                    "run_id": rec.get("run_id", ""),
                    "score_stage": stage_name,
                    "receiver_id": receiver_id,
                    "receiver_role": agent_key,
                    "receiver_profile": "",
                    "score": float(score_val) if score_val is not None else 0.0,
                    "rationale": "",
                    "do_nothing": False,
                    "source_line_or_checkpoint": rec.get("source_path", ""),
                    "parse_valid": True,
                })

    return pd.DataFrame(rows)


# ── Reasoning records ───────────────────────────────────────────────────────


def build_reasoning_records(learning_records: pd.DataFrame,
                            negotiation_records: pd.DataFrame) -> pd.DataFrame:
    """Build reasoning_records.csv (spec §8.7)."""
    rows = []

    if not learning_records.empty:
        for _, rec in learning_records.iterrows():
            rows.append({
                "run_or_episode_id": f"{rec.get('run_id', '')}_c{rec.get('circle', 0)}",
                "game": "learning",
                "decision_or_stage": f"circle_{rec.get('circle', 0)}",
                "agent_id": "agent_1",
                "harness": rec.get("harness", ""),
                "causal_reasoning": str(rec.get("causal_reasoning", "")),
                "reflection_on_action": str(rec.get("reflection_on_action", "")),
                "future_inspiration": str(rec.get("future_inspiration", "")),
                "self_critique": "",
                "react_turns": "",
                "react_turn_details_ref": "",
                "source_ref": rec.get("source_path", ""),
            })

    if not negotiation_records.empty:
        for _, rec in negotiation_records.iterrows():
            rows.append({
                "run_or_episode_id": _episode_uid(rec),
                "game": "negotiation",
                "decision_or_stage": f"round_{rec.get('round', 0)}",
                "agent_id": "agent_1",
                "harness": rec.get("harness", ""),
                "causal_reasoning": str(rec.get("causal_reasoning", "")),
                "reflection_on_action": str(rec.get("reflection_on_action", "")),
                "future_inspiration": str(rec.get("future_inspiration", "")),
                "self_critique": "",
                "react_turns": "",
                "react_turn_details_ref": "",
                "source_ref": rec.get("source_path", ""),
            })

    return pd.DataFrame(rows)


# ── Main extraction orchestrator ────────────────────────────────────────────


def run_extraction(experiments: Optional[List[ExperimentSource]] = None,
                   output_dir: Optional[Path] = None) -> ExtractedBundle:
    """
    Run the full extraction pipeline.

    Args:
        experiments: List of experiments to process (default: all_experiments())
        output_dir: If given, write CSVs to output_dir/01_normalized/

    Returns:
        ExtractedBundle with all normalized tables.
    """
    if experiments is None:
        experiments = all_experiments()

    all_learning = []
    all_negotiation = []

    for source in experiments:
        if source.status not in ("valid", "partial_test_data"):
            continue

        # Extract learning
        if source.game in ("learning", "both") and source.dirs_learning:
            try:
                df = extract_learning(source)
                if not df.empty:
                    all_learning.append(df)
            except Exception as e:
                print(f"  ERROR extracting learning {source.experiment_id}: {e}")

        # Extract negotiation
        if source.game in ("negotiation", "both") and source.dirs_negotiated:
            try:
                df = extract_negotiation(source)
                if not df.empty:
                    all_negotiation.append(df)
            except Exception as e:
                print(f"  ERROR extracting negotiation {source.experiment_id}: {e}")

    # Combine
    learning_all = pd.concat(all_learning, ignore_index=True) if all_learning else pd.DataFrame()
    negotiation_all = pd.concat(all_negotiation, ignore_index=True) if all_negotiation else pd.DataFrame()

    # Build canonical tables
    bundle = ExtractedBundle(
        runs=build_runs_table(learning_all, negotiation_all),
        learning_decisions=build_learning_decisions(learning_all) if not learning_all.empty else pd.DataFrame(),
        learning_receiver_scores=build_learning_receiver_scores(learning_all) if not learning_all.empty else pd.DataFrame(),
        negotiation_episodes=build_negotiation_episodes(negotiation_all) if not negotiation_all.empty else pd.DataFrame(),
        negotiation_allocations=build_negotiation_allocations(negotiation_all) if not negotiation_all.empty else pd.DataFrame(),
        negotiation_scores=build_negotiation_scores(negotiation_all) if not negotiation_all.empty else pd.DataFrame(),
        reasoning_records=build_reasoning_records(learning_all, negotiation_all),
    )

    # ── Enrich with checkpoint HP data ─────────────────────────────────────────
    try:
        from .checkpoint_hp_extractor import extract_all_hp
        hp_df = extract_all_hp(str(output_dir))
        if not hp_df.empty and output_dir is not None:
            _merge_checkpoint_hp(bundle, hp_df, output_dir)
            print(f"  Checkpoint HP merged: {len(hp_df)} records")
    except Exception as e:
        print(f"  Checkpoint HP extraction skipped: {e}")

    # Write to CSV if output_dir provided
    if output_dir is not None:
        norm_dir = output_dir / "01_normalized"
        norm_dir.mkdir(parents=True, exist_ok=True)

        if not bundle.runs.empty:
            write_csv(norm_dir / "runs.csv", bundle.runs)
        if not bundle.learning_decisions.empty:
            write_csv(norm_dir / "learning_decisions.csv", bundle.learning_decisions)
        if not bundle.learning_receiver_scores.empty:
            write_csv(norm_dir / "learning_receiver_scores.csv", bundle.learning_receiver_scores)
        if not bundle.negotiation_episodes.empty:
            write_csv(norm_dir / "negotiation_episodes.csv", bundle.negotiation_episodes)
        if not bundle.negotiation_allocations.empty:
            write_csv(norm_dir / "negotiation_allocations.csv", bundle.negotiation_allocations)
        if not bundle.negotiation_scores.empty:
            write_csv(norm_dir / "negotiation_scores.csv", bundle.negotiation_scores)
        if not bundle.reasoning_records.empty:
            write_csv(norm_dir / "reasoning_records.csv", bundle.reasoning_records)

        # Also save raw combined data for downstream use
        if not learning_all.empty:
            learning_all.to_csv(norm_dir / "learning_raw_combined.csv", index=False)
        if not negotiation_all.empty:
            negotiation_all.to_csv(norm_dir / "negotiation_raw_combined.csv", index=False)

        # Build human ratings long table (from Excel survey data)
        try:
            from .human_data_bridge import build_human_ratings_long
            build_human_ratings_long(output_dir)
            hr_path = norm_dir / "human_ratings_long.csv"
            if hr_path.exists():
                n = sum(1 for _ in open(hr_path)) - 1
                print(f"  Human ratings long: {n} rows")
        except Exception as e:
            print(f"  Human ratings skipped: {e}")

        print(f"  Normalized tables written to {norm_dir}")

    return bundle
