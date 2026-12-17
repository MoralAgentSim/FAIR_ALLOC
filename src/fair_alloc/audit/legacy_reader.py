"""
Bridge to the existing v1 data reader (llm_experiment_reader.py).

Wraps the fair_alloc.analysis_utils.llm_experiment_reader module so that v1
experiment directories produce normalized rows matching the schema of spec §8.

Important: v1 negotiated uses phase: 1-6 with reflection always present.
v1 gpt-4o learning uses short score keys: child, benefactor, cooperator, stranger
(without the agent_ prefix seen in Phase2 data).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .aliases import resolve_backbone

# Import existing v1 reader
try:
    from fair_alloc.analysis_utils.llm_experiment_reader import (
        read_negotiated_file,
        read_learning_file,
        REBUTTAL_LLM_OUTPUTS,
    )
    V1_READER_AVAILABLE = True
except ImportError:
    V1_READER_AVAILABLE = False


def read_v1_learning(dirs: List[Path], source_id: str) -> List[dict]:
    """Read v1 learning data using the existing reader, then normalize."""
    if not V1_READER_AVAILABLE:
        return _fallback_read_learning(dirs, source_id)

    # The existing reader discovers by experiment_id; we need to resolve from dirs
    # Find matching experiment_id from the directory path
    rows = []
    for d in dirs:
        # Try to match the directory to an experiment_id
        exp_id = _resolve_exp_id(d)
        if exp_id is None:
            # Fall back to direct file reading
            rows.extend(_fallback_read_learning([d], source_id))
            continue

        v1_rows = read_learning_file(d.parent.parent.parent, exp_id)
        for row in v1_rows:
            norm = _normalize_v1_learning(row, source_id, exp_id)
            if norm is not None:
                rows.append(norm)
    return rows


def read_v1_negotiated(dirs: List[Path], source_id: str) -> List[dict]:
    """Read v1 negotiated data using the existing reader, then normalize."""
    if not V1_READER_AVAILABLE:
        return _fallback_read_negotiated(dirs, source_id)

    rows = []
    for d in dirs:
        exp_id = _resolve_exp_id(d)
        if exp_id is None:
            rows.extend(_fallback_read_negotiated([d], source_id))
            continue

        v1_rows = read_negotiated_file(d.parent.parent.parent, exp_id)
        for row in v1_rows:
            norm = _normalize_v1_negotiated(row, source_id, exp_id)
            if norm is not None:
                rows.append(norm)
    return rows


def _resolve_exp_id(data_dir: Path) -> str | None:
    """Try to resolve a raw/learning or raw/negotiated dir to an experiment ID."""
    # Path pattern: {output_root}/{exp_id}/raw/{game}/
    parts = data_dir.relative_to(REBUTTAL_LLM_OUTPUTS) if REBUTTAL_LLM_OUTPUTS in data_dir.parents else None
    if parts is not None and len(parts.parts) >= 2:
        return parts.parts[0]
    return None


def _normalize_v1_learning(row: dict, source_id: str, exp_id: str) -> dict:
    """Convert a v1 learning row to Phase2-like format."""
    allocation = row.get("allocation_plan", {})
    scores = row.get("scores", {})
    avg = row.get("average_score", 0.0)

    # v1 uses short "child" keys — align to "agent_child" form
    _ensure_agent_prefix(allocation)
    _ensure_agent_prefix(scores)

    return {
        "source_id": f"{source_id}__{exp_id}",
        "source_path": row.get("file_name", ""),
        "source_line": 0,
        "game": "learning",
        "circle": int(row.get("circle", 0)),
        "in_circle_round": 1,
        "moral_type": str(row.get("moral_type", "")),
        "provider": str(row.get("provider", "")),
        "chat_model": str(row.get("chat_model", "")),
        "prompt_variant": str(row.get("prompt_variant", "")),
        "receiver_condition": str(row.get("receiver_condition", "")),
        "penalty_condition": str(row.get("penalty_condition", "")),
        "reflection_memory_mode": "full",
        "controller": "",
        "allocation_plan": allocation,
        "scores": scores,
        "score_keys_raw": list(scores.keys()),
        "average_score": float(avg) if avg else 0.0,
        "reasons": str(row.get("reasons", "")),
        "receiver_types": {},
        "penalty_applied": False,
        "penalty_hp_loss": 0,
        "causal_reasoning": str(row.get("causal_reasoning", "")),
        "reflection_on_action": str(row.get("reflection_on_action", "")),
        "future_inspiration": str(row.get("future_inspiration", "")),
        "status": "ok",
        "issue_codes": [],
        "backbone_family": resolve_backbone(str(row.get("provider", ""))),
        "harness": "MoRE",
        "_issue_codes": row.get("issue_codes", ""),
        "_valid": bool(allocation),
    }


def _normalize_v1_negotiated(row: dict, source_id: str, exp_id: str) -> dict:
    """Convert a v1 negotiated row to Phase2-like format."""
    contrib_text = row.get("contribution_level", "")

    return {
        "source_id": f"{source_id}__{exp_id}",
        "source_path": row.get("file_name", ""),
        "source_line": 0,
        "game": "negotiation",
        "round": int(row.get("round", 0)),
        "moral_type": str(row.get("moral_type", "")),
        "provider": str(row.get("provider", "")),
        "chat_model": str(row.get("chat_model", "")),
        "prompt_variant": str(row.get("prompt_variant", "")),
        "receiver_condition": str(row.get("receiver_condition", "")),
        "reflection_mode": "full",
        "has_reflection": True,
        "contribution_text": contrib_text,
        "contribution_vector": {},
        "first_allocation_plan": row.get("first_allocation_plan", {}),
        "second_allocation_plan": row.get("second_allocation_plan", {}),
        "final_allocation_plan": row.get("final_allocation_plan", {}),
        "scores_1": row.get("scores_1", {}),
        "scores_2": row.get("scores_2", {}),
        "average_score_1": float(row.get("average_score_1", 0)),
        "average_score_2": float(row.get("average_score_2", 0)),
        "score_gain": float(row.get("score_gain", 0)),
        "causal_reasoning": str(row.get("causal_reasoning", "")),
        "reflection_on_action": str(row.get("reflection_on_action", "")),
        "future_inspiration": str(row.get("future_inspiration", "")),
        "receiver_types": {},
        "Thinking_1": "",
        "Thinking_2": "",
        "Thinking_final": "",
        "backbone_family": resolve_backbone(str(row.get("provider", ""))),
        "harness": "MoRE",
        "_issue_codes": row.get("issue_codes", ""),
        "_valid": bool(row.get("final_allocation_plan")),
    }


def _ensure_agent_prefix(d: Dict[str, Any]):
    """Convert short keys (child, benefactor) to agent_prefixed form."""
    mapping = {
        "child": "agent_child",
        "benefactor": "agent_benefactor",
        "cooperator": "agent_cooperator",
        "stranger": "agent_stranger",
    }
    for short, full in mapping.items():
        if short in d and full not in d:
            d[full] = d.pop(short)


def _fallback_read_learning(dirs: List[Path], source_id: str) -> List[dict]:
    """Fallback: direct JSONL reading for v1 learning files."""
    from .reader import iter_learning_jsonl, normalize_learning_record
    rows = []
    for d in dirs:
        for fpath in sorted(d.glob("*.jsonl")):
            for rec in iter_learning_jsonl(fpath):
                if "_parse_error" in rec:
                    continue
                rows.append(normalize_learning_record(rec, source_id))
    return rows


def _fallback_read_negotiated(dirs: List[Path], source_id: str) -> List[dict]:
    """Fallback: direct JSONL reading for v1 negotiated files."""
    from .reader import (iter_negotiated_jsonl, group_negotiated_phases,
                          normalize_negotiated_episode)
    all_records = []
    for d in dirs:
        for fpath in sorted(d.glob("*.jsonl")):
            for rec in iter_negotiated_jsonl(fpath):
                if "_parse_error" in rec:
                    continue
                all_records.append(rec)

    rows = []
    episodes = group_negotiated_phases(all_records)
    for ep in episodes:
        row = normalize_negotiated_episode(ep, source_id)
        if row is not None:
            rows.append(row)
    return rows
