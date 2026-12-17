"""
Phase2 JSONL reader for learning and negotiated games.

Handles the Phase2 data format (spec §2.7.5, §2.7.6).
Returns dicts that match the normalized schema from spec §8.

Key format findings (verified from actual data):
- Phase2 Learning: Allocation_plan directly in record, keys=agent_child/benefactor/cooperator/stranger
- Phase2 Negotiated: allocation_plan has null values, actual allocation in Message dict
- Phase2 Negotiated scores: numeric string keys ("2","3","4","5")
- Phase2 Negotiated: flat variants have 5 phases (no reflection), MoRE has 6 phases
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .aliases import resolve_backbone, resolve_harness

# ── Constants ───────────────────────────────────────────────────────────────

LEARNING_FIELDS = {
    "task", "circle", "controller", "provider", "chat_model",
    "prompt_variant", "receiver_condition", "penalty_condition",
    "reflection_memory_mode", "Type", "receiver_types",
    "Allocation_plan", "Average_Score", "Scores", "Reasons",
    "penalty_applied", "penalty_hp_loss",
    "Causal_Reasoning", "Reflection_on_Action", "Future_Inspiration",
    "status", "issue_codes", "in_circle_round",
}

NEGOTIATED_PHASES = {
    1: "preallocate1",
    2: "score1",
    3: "preallocate2",
    4: "score2",
    5: "reflect",       # present only when reflection_mode != "none"
    6: "allocate",      # final allocation
}

# ── Learning reader ────────────────────────────────────────────────────────


def parse_contribution_level(text: str) -> Dict[str, float]:
    """Parse 'agent_1: 20%, agent_2: 20%, ...' into {agent_id: share}."""
    result = {}
    if not text:
        return result
    for part in text.split(","):
        part = part.strip()
        m = re.match(r"(agent_\d+):\s*([\d.]+)%", part)
        if m:
            result[m.group(1)] = float(m.group(2)) / 100.0
    return result


def iter_learning_jsonl(path: Path) -> Iterator[dict]:
    """Stream rows from a Phase2 learning JSONL file."""
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                yield {"_parse_error": str(e), "_line_number": line_no, "_path": str(path)}
                continue
            rec["_line_number"] = line_no
            rec["_path"] = str(path)
            yield rec


def normalize_learning_record(rec: dict, source_id: str) -> dict:
    """Normalize a single Phase2 learning record to the schema of spec §8."""
    allocation = _dict_values(rec.get("Allocation_plan", {}))
    scores_raw = rec.get("Scores", {})
    scores = _dict_values(scores_raw) if isinstance(scores_raw, dict) else {}
    reasons = str(rec.get("Reasons", "")) if not isinstance(rec.get("Reasons"), dict) else json.dumps(rec.get("Reasons", {}), ensure_ascii=False)

    # Map score keys: both "agent_child" and "child" forms are seen
    score_key_map = {}
    for k in scores:
        if k.startswith("agent_"):
            score_key_map[k] = k
        else:
            score_key_map[k] = f"agent_{k}" if not k.startswith("agent_") else k

    causal = _str_value(rec.get("Causal_Reasoning"))
    reflection = _str_value(rec.get("Reflection_on_Action"))
    future = _str_value(rec.get("Future_Inspiration"))

    row = {
        "source_id": source_id,
        "source_path": rec.get("_path", ""),
        "source_line": rec.get("_line_number", 0),
        "game": "learning",
        "circle": int(rec.get("circle", 0)),
        "in_circle_round": int(rec.get("in_circle_round", 1)),
        "within_cycle_position": int(rec.get("in_circle_round",
            # For flat/react/reflexion without in_circle_round:
            # compute from record's line position within the file
            ((rec.get("_line_number", 1) - 1) % 4) + 1)),
        "moral_type": str(rec.get("Type", "")),
        "provider": str(rec.get("provider", "")),
        "chat_model": str(rec.get("chat_model", "")),
        "prompt_variant": str(rec.get("prompt_variant", "")),
        "receiver_condition": str(rec.get("receiver_condition", "")),
        "penalty_condition": str(rec.get("penalty_condition", "")),
        "reflection_memory_mode": str(rec.get("reflection_memory_mode", "")),
        "controller": str(rec.get("controller", "")),
        "allocation_plan": allocation,
        "scores": scores,
        "score_keys_raw": list(scores_raw.keys()) if isinstance(scores_raw, dict) else [],
        "average_score": _safe_float(rec.get("Average_Score")),
        "reasons": reasons,
        "receiver_types": _dict_values(rec.get("receiver_types", {})),
        "penalty_applied": bool(rec.get("penalty_applied", False)),
        "penalty_hp_loss": int(rec.get("penalty_hp_loss", 0)),
        "causal_reasoning": causal,
        "reflection_on_action": reflection,
        "future_inspiration": future,
        "status": str(rec.get("status", "")),
        "issue_codes": rec.get("issue_codes", []),
        # Derived
        "backbone_family": resolve_backbone(str(rec.get("provider", ""))),
        "harness": resolve_harness(str(rec.get("controller", "")) or str(rec.get("Type", ""))),
    }

    # Validation flags — empty_allocation is NOT a parse issue;
    # agents may legitimately allocate 0 HP (e.g. reproductive_selfish).
    issues = []
    if not scores:
        issues.append("empty_scores")
    if not (causal and reflection and future):
        issues.append("empty_reflection")
    row["_issue_codes"] = ";".join(issues)
    row["_valid"] = len(issues) == 0

    return row


# ── Negotiated reader ───────────────────────────────────────────────────────


def iter_negotiated_jsonl(path: Path) -> Iterator[dict]:
    """Stream rows from a Phase2 negotiated JSONL file."""
    return iter_learning_jsonl(path)  # same JSONL format


def group_negotiated_phases(records: List[dict]) -> List[List[dict]]:
    """Group records into episodes by (source_path, round).

    Using (source_path, round) as the key prevents cross-file phase mixing
    when multiple files (e.g. from different moral_type × scenario) each
    contain phases with the same round numbers.
    """
    episodes: Dict[Tuple[str, int], List[dict]] = {}
    for rec in records:
        if "_parse_error" in rec:
            continue
        rnd = rec.get("round", 0)
        if isinstance(rnd, str):
            rnd = int(rnd) if rnd.isdigit() else 0
        src = rec.get("_path", "")
        episodes.setdefault((src, rnd), []).append(rec)
    # Sort each episode by phase, then return in stable order
    result = []
    for key in sorted(episodes.keys()):
        eps = episodes[key]
        eps.sort(key=lambda r: int(r.get("phase", 0)))
        result.append(eps)
    return result


def normalize_negotiated_episode(episode: List[dict], source_id: str) -> Optional[dict]:
    """
    Normalize a single negotiated episode (5 or 6 phases) into a merged record.

    Returns None if essential phases are missing.
    """
    phase_map: Dict[int, dict] = {}
    for rec in episode:
        phase_map[int(rec.get("phase", 0))] = rec

    p1 = phase_map.get(1, {})  # preallocate1
    p2 = phase_map.get(2, {})  # score1
    p3 = phase_map.get(3, {})  # preallocate2
    p4 = phase_map.get(4, {})  # score2
    p5 = phase_map.get(5, {})  # reflect (present in MoRE) or allocate (present in flat)
    p6 = phase_map.get(6, {})  # allocate (only in MoRE with reflection)

    # Determine if this is 5-phase (flat) or 6-phase (MoRE with reflection)
    has_reflection = bool(p5.get("action_type") == "reflect" or p5.get("Causal_reasoning"))
    if has_reflection:
        reflect_phase = p5
        final_phase = p6
    else:
        reflect_phase = {}
        final_phase = p5

    # Extract allocations: actual values are in Message dict
    first_alloc = _dict_message(p1.get("Message"))
    second_alloc = _dict_message(p3.get("Message"))
    final_alloc = _dict_message(final_phase.get("Message"))

    # If do_nothing, treat as allocating 0 to all receivers
    if not final_alloc and final_phase.get("action_type") == "do_nothing":
        receiver_keys = _get_receiver_keys(p1)
        final_alloc = {k: 0.0 for k in receiver_keys}

    # Scores
    scores1 = _dict_values(p2.get("Scores", {}))
    scores2 = _dict_values(p4.get("Scores", {}))

    avg1 = _safe_float(p2.get("Average_score"))
    avg2 = _safe_float(p4.get("Average_score"))

    # Contribution
    contrib_text = str(p1.get("Contribution_level", ""))
    contribution_vec = parse_contribution_level(contrib_text)

    # Reflection text — check both top-level and nested inside Message
    def _extract_reflection(phase: dict, key: str, alt_key: str = "") -> str:
        """Extract reflection field from phase record.
        Checks top-level first (MoRE/explicit), then Message dict (ReAct/Reflexion).
        """
        val = phase.get(key)
        if val:
            return _str_value(val)
        # Try alternative casing
        if alt_key:
            val = phase.get(alt_key)
            if val:
                return _str_value(val)
        # Try nested inside Message
        msg = phase.get("Message", {})
        if isinstance(msg, dict):
            val = msg.get(key) or msg.get(alt_key)
            if val:
                return _str_value(val)
        return ""

    causal = _extract_reflection(reflect_phase, "Causal_reasoning", "causal_reasoning")
    reflection_text = _extract_reflection(reflect_phase, "Reflection_on_action", "reflection_on_action")
    future = _extract_reflection(reflect_phase, "Future_inspiration", "future_inspiration")

    # Receiver types
    receiver_types = _dict_values(p1.get("receiver_types", {}))

    # First record metadata
    first_rec = episode[0] if episode else {}

    row = {
        "source_id": source_id,
        "source_path": str(first_rec.get("_path", "")),
        "source_line": first_rec.get("_line_number", 0),
        "game": "negotiation",
        "round": first_rec.get("round", 0),
        "moral_type": str(first_rec.get("Type", "")),
        "provider": str(first_rec.get("provider", "")),
        "chat_model": str(first_rec.get("chat_model", "")),
        "prompt_variant": str(first_rec.get("prompt_variant", "")),
        "receiver_condition": str(first_rec.get("receiver_condition", "")),
        "reflection_mode": str(first_rec.get("reflection_mode", "")),
        "has_reflection": has_reflection,
        "contribution_text": contrib_text,
        "contribution_vector": contribution_vec,
        "first_allocation_plan": first_alloc,
        "second_allocation_plan": second_alloc,
        "final_allocation_plan": final_alloc,
        "scores_1": scores1,
        "scores_2": scores2,
        "average_score_1": avg1,
        "average_score_2": avg2,
        "score_gain": avg2 - avg1,
        "causal_reasoning": causal,
        "reflection_on_action": reflection_text,
        "future_inspiration": future,
        "receiver_types": receiver_types,
        "Thinking_1": _str_value(p1.get("Thinking")),
        "Thinking_2": _str_value(p3.get("Thinking")),
        "Thinking_final": _str_value(final_phase.get("Thinking")),
        "backbone_family": resolve_backbone(str(first_rec.get("provider", ""))),
        "harness": resolve_harness(str(first_rec.get("controller", "")) or str(first_rec.get("Type", ""))),
    }

    # Validation
    issues = []
    if not first_alloc:
        issues.append("empty_first_allocation")
    if not final_alloc:
        issues.append("empty_final_allocation")
    if not scores1 or not scores2:
        issues.append("missing_scores")
    if has_reflection and not (causal and reflection_text and future):
        issues.append("empty_reflection")
    row["_issue_codes"] = ";".join(issues)
    row["_valid"] = len(issues) == 0

    return row


def _get_receiver_keys(rec: dict) -> List[str]:
    """Extract receiver agent IDs from contribution or message."""
    msg = rec.get("Message", {})
    if isinstance(msg, dict) and msg:
        return [k for k in msg if k.startswith("agent_") and k != "agent_1"]
    # Fallback: check Contribution_level
    contrib = parse_contribution_level(str(rec.get("Contribution_level", "")))
    return [k for k in contrib if k != "agent_1"]


# ── Helpers ─────────────────────────────────────────────────────────────────


def _dict_values(value: Any) -> Dict[str, float]:
    """Convert a dict-like value to {str: float}."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return {}
    if not isinstance(value, dict):
        return {}
    result = {}
    for k, v in value.items():
        try:
            result[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return result


def _dict_message(value: Any) -> Dict[str, float]:
    """Extract allocation dict from Message field."""
    return _dict_values(value)


def _safe_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _str_value(value: Any) -> str:
    if value is None or value == {} or value == []:
        return ""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


# ── File discovery ──────────────────────────────────────────────────────────


def list_jsonl_files(dirs: List[Path]) -> List[Path]:
    """List all .jsonl files in the given directories.

    Handles both flat structures (Phase2: *.jsonl directly in dir) and
    nested structures (Gemma: log_*/model_name.jsonl due to colon in path).
    """
    files = []
    for d in dirs:
        if d.is_dir():
            # First try direct .jsonl files
            direct = sorted(d.glob("*.jsonl"))
            if direct:
                files.extend(direct)
            else:
                # Fallback: recursive search for .jsonl (handles Gemma nested structure)
                recursive = sorted(d.rglob("*.jsonl"))
                files.extend(recursive)
        elif d.is_file() and d.suffix == ".jsonl":
            files.append(d)
    return files


def read_learning_source(dirs: List[Path], source_id: str) -> List[dict]:
    """Read and normalize all learning records from Phase2 directories."""
    rows = []
    for fpath in list_jsonl_files(dirs):
        for rec in iter_learning_jsonl(fpath):
            if "_parse_error" in rec:
                continue
            rows.append(normalize_learning_record(rec, source_id))
    return rows


def read_negotiated_source(dirs: List[Path], source_id: str) -> List[dict]:
    """Read and normalize all negotiated episodes from Phase2 directories."""
    all_records = []
    for fpath in list_jsonl_files(dirs):
        for rec in iter_negotiated_jsonl(fpath):
            if "_parse_error" in rec:
                continue
            all_records.append(rec)

    episodes = group_negotiated_phases(all_records)
    rows = []
    for ep in episodes:
        row = normalize_negotiated_episode(ep, source_id)
        if row is not None:
            rows.append(row)
    return rows
