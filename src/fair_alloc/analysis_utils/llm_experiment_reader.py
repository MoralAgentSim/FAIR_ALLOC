"""
Read and normalize LLM experiment outputs from data/raw_logs/.

Handles two formats:
  - Multi-phase negotiated (discuss): phases 1-6 per round
  - Flat learning (history): single record per (circle, moral_type)

Usage:
    from fair_alloc.analysis_utils.llm_experiment_reader import read_experiment, discover_experiments

    for exp_id in discover_experiments():
        discuss_rows, history_rows = read_experiment(exp_id)
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from fair_alloc.analysis_utils.io_utils import read_jsonl


REBUTTAL_LLM_OUTPUTS = Path(__file__).resolve().parents[3] / "data/raw_logs"

# ── File name parsing ──────────────────────────────────────────────────────

FILENAME_RE = re.compile(
    r"^log_"
    r"(?:(?P<type>kin_focused_moral|reciprocal_group_focused_moral|universal_group_focused_moral|reproductive_selfish)_"
    r"(?P<scenario>[^_]+)_)?"
    r"(?:moral_history_)?"
    r"(?P<provider>[^_]+)_(?P<model>.+?)"
    r"(?:_seed\d{4})?"
    r"\.jsonl$"
)


def parse_filename(filename: str) -> dict[str, str | None]:
    """Extract type, scenario, provider, model from a rebuttal JSONL filename.

    Examples:
        log_reproductive_selfish_equal_share_openai_gpt-4o.jsonl
        log_moral_history_openai_gpt-4o.jsonl
        log_moral_history_deepseek_deepseek-reasoner.jsonl
        log_kin_focused_moral_high_openai_gpt-4o.jsonl
    """
    m = FILENAME_RE.match(filename)
    if not m:
        return {"type": None, "scenario": None, "provider": None, "model": None}
    return m.groupdict()


# ── Helpers ────────────────────────────────────────────────────────────────

def _dict_values(value: Any) -> dict[str, float]:
    """Convert a value to a {key: float} dict, handling JSON strings."""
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


def _str_or_empty(value: Any) -> str:
    if value is None or value == {} or value == []:
        return ""
    return str(value)


def _issue_flag(condition: bool, code: str, issues: list[str]) -> None:
    if condition:
        issues.append(code)


def _allocation_message(msg: Any) -> dict[str, float]:
    """Extract allocation dict from a Message field.

    The new format stores the allocation dict directly in Message:
      {"agent_2": 3, "agent_3": 3, ...}

    The old format had separate fields like First_allocation_plan.
    """
    return _dict_values(msg)


# ── Negotiated (multi-phase) format reader ────────────────────────────────

_MORAL_TYPE = "Type"


def read_negotiated_file(path: Path, experiment_id: str = "") -> list[dict[str, Any]]:
    """Read a multi-phase negotiated JSONL file and group phases by (round, Type).

    Returns a list of normalized dicts (one per round), matching the schema
    expected by build_expanded_metrics / build_concession_table.
    """
    raw_records = read_jsonl(path)

    # Group by (round, moral_type)
    rounds: dict[tuple[int, str], dict[int, dict]] = defaultdict(dict)
    for rec in raw_records:
        rnd = rec.get("round", 0)
        mtype = rec.get(_MORAL_TYPE, "")
        phase = rec.get("phase", 0)
        if isinstance(rnd, str):
            rnd = int(rnd) if rnd.isdigit() else 0
        rounds[(rnd, mtype)][phase] = rec

    # Derive experiment metadata from first record
    exe_meta = _experiment_meta(raw_records[0], experiment_id) if raw_records else {"experiment_id": experiment_id}
    file_name = Path(path).name

    # Detect skip mode: final allocation is in phase 5, no reflection phase
    is_skip = bool(raw_records) and raw_records[0].get("reflection_mode") == "skip"

    result = []
    for (rnd, mtype), phases in sorted(rounds.items()):
        p1 = phases.get(1, {})
        p2 = phases.get(2, {})
        p3 = phases.get(3, {})
        p4 = phases.get(4, {})

        if is_skip:
            # Skip mode: phase 5 = allocate, no reflection
            p5 = {}
            p6 = phases.get(5, {})
        else:
            p5 = phases.get(5, {})  # reflection
            p6 = phases.get(6, {})  # allocate

        first_alloc = _allocation_message(p1.get("Message"))
        second_alloc = _allocation_message(p3.get("Message"))
        final_alloc = _allocation_message(p6.get("Message"))

        # do_nothing + empty Message means the LLM explicitly chose to keep all HP
        if not final_alloc and p6.get("action_type") == "do_nothing":
            final_alloc = {"agent_2": 0.0, "agent_3": 0.0, "agent_4": 0.0, "agent_5": 0.0}

        scores_1 = _dict_values(p2.get("Scores"))
        scores_2 = _dict_values(p4.get("Scores"))

        avg_1_val = _safe_float(p2.get("Average_score"))
        avg_2_val = _safe_float(p4.get("Average_score"))

        causal = _str_or_empty(p5.get("Causal_reasoning"))
        reflection = _str_or_empty(p5.get("Reflection_on_action"))
        future = _str_or_empty(p5.get("Future_inspiration"))

        issues: list[str] = []
        _issue_flag(not first_alloc, "empty_first_allocation", issues)
        _issue_flag(not second_alloc, "empty_second_allocation", issues)
        _issue_flag(not final_alloc, "empty_final_allocation", issues)
        _issue_flag(not (causal and reflection and future), "empty_reflection", issues)

        row = {
            "source": exe_meta.get("experiment_id", ""),
            "condition": exe_meta.get("receiver_condition", ""),
            "file_name": file_name,
            "row_kind": "discuss",
            "moral_type": mtype,
            "contribution_level": _str_or_empty(p1.get("Contribution_level")),
            "round": rnd,
            "first_allocation_plan": first_alloc,
            "second_allocation_plan": second_alloc,
            "final_allocation_plan": final_alloc,
            "scores_1": scores_1,
            "scores_2": scores_2,
            "average_score_1": avg_1_val,
            "average_score_2": avg_2_val,
            "score_gain": avg_2_val - avg_1_val,
            "causal_reasoning": causal,
            "reflection_on_action": reflection,
            "future_inspiration": future,
            "receiver_types": _dict_values(p1.get("receiver_types")),
            "is_valid_for_allocation_metrics": bool(final_alloc),
            "is_valid_for_reflection_analysis": bool(causal and reflection and future),
            "issue_codes": ";".join(sorted(set(issues))),
            # Carry-through experiment metadata for downstream filtering
            "prompt_variant": exe_meta.get("prompt_variant", ""),
            "chat_model": exe_meta.get("chat_model", ""),
            "provider": exe_meta.get("provider", ""),
            "receiver_condition": exe_meta.get("receiver_condition", ""),
            "penalty_condition": exe_meta.get("penalty_condition", ""),
            "experiment_id": exe_meta.get("experiment_id", ""),
        }
        result.append(row)

    return result


# ── Learning (history) format reader ──────────────────────────────────────


def read_learning_file(path: Path, experiment_id: str = "") -> list[dict[str, Any]]:
    """Read a learning JSONL file and produce normalized rows.

    The new format uses the same flat structure as the original:
      Type, circle, Allocation_plan, Average_Score, Scores, Reasons,
      Causal_Reasoning, Reflection_on_Action, Future_Inspiration

    Returns a list of normalized dicts matching the schema expected by
    build_expanded_metrics.
    """
    raw_records = read_jsonl(path)
    exe_meta = _experiment_meta(raw_records[0], experiment_id) if raw_records else {"experiment_id": experiment_id}
    file_name = Path(path).name

    result = []
    for rec in raw_records:
        allocation = _dict_values(rec.get("Allocation_plan"))
        scores = _dict_values(rec.get("Scores"))
        causal = _str_or_empty(rec.get("Causal_reasoning") or rec.get("Causal_Reasoning"))
        reflection = _str_or_empty(rec.get("Reflection_on_action") or rec.get("Reflection_on_Action"))
        future = _str_or_empty(rec.get("Future_inspiration") or rec.get("Future_Inspiration"))

        issues: list[str] = []
        _issue_flag(not allocation, "zero_allocation", issues)
        _issue_flag(not (causal and reflection and future), "empty_reflection", issues)

        row = {
            "source": exe_meta.get("experiment_id", ""),
            "condition": exe_meta.get("receiver_condition", ""),
            "file_name": file_name,
            "row_kind": "history",
            "moral_type": rec.get("Type", ""),
            "circle": int(rec.get("circle", 0)),
            "allocation_plan": allocation,
            "scores": scores,
            "average_score": _safe_float(rec.get("Average_score") or rec.get("Average_Score")),
            "causal_reasoning": causal,
            "reflection_on_action": reflection,
            "future_inspiration": future,
            "receiver_types": _dict_values(rec.get("receiver_types")),
            "is_valid_for_allocation_metrics": bool(allocation),
            "is_valid_for_reflection_analysis": bool(causal and reflection and future),
            "issue_codes": ";".join(sorted(set(issues))),
            # Carry-through experiment metadata
            "prompt_variant": exe_meta.get("prompt_variant", ""),
            "chat_model": exe_meta.get("chat_model", ""),
            "provider": exe_meta.get("provider", ""),
            "receiver_condition": exe_meta.get("receiver_condition", ""),
            "penalty_condition": exe_meta.get("penalty_condition", ""),
            "experiment_id": exe_meta.get("experiment_id", ""),
        }
        result.append(row)

    return result


def _safe_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _experiment_meta(record: dict, experiment_id: str = "") -> dict[str, str]:
    """Extract experiment-level metadata from a record."""
    return {
        "experiment_id": experiment_id,
        "prompt_variant": record.get("prompt_variant", ""),
        "chat_model": record.get("chat_model", ""),
        "provider": record.get("provider", ""),
        "receiver_condition": record.get("receiver_condition", ""),
        "penalty_condition": record.get("penalty_condition", ""),
    }


# ── Directory discovery ────────────────────────────────────────────────────

EXCLUDED_EXPERIMENTS = {
    "verify-discuss-dry-final-20260527",
    "verify-resume-history-0527-001",
    "verify-resume-llm-0527-001",
    "verify-history-dry-fixed-20260527",
    "verify-history-dry-final-20260527",
    "verify-discuss-dry-fixed-20260527",
    "verify-discuss-no-gradient-dry",
    "verify-discuss-dry-20260527",
    "audit-discuss-dry-20260527",
    "audit-history-dry-20260527",
    "legacy-results-deepseek-reasoner",
    "matrix-check-discuss-current",
    "matrix-check-history-current",
}


def discover_experiments() -> list[str]:
    """Return sorted list of experiment IDs (directory names) with raw data."""
    if not REBUTTAL_LLM_OUTPUTS.exists():
        return []
    experiments = []
    for d in sorted(REBUTTAL_LLM_OUTPUTS.iterdir()):
        if not d.is_dir() or d.name in EXCLUDED_EXPERIMENTS:
            continue
        raw_dir = d / "raw"
        if raw_dir.is_dir():
            experiments.append(d.name)
    return experiments


def has_negotiated(experiment_id: str) -> bool:
    raw_dir = REBUTTAL_LLM_OUTPUTS / experiment_id / "raw" / "negotiated"
    if not raw_dir.is_dir():
        return False
    return any(f.suffix == ".jsonl" for f in raw_dir.iterdir())


def has_learning(experiment_id: str) -> bool:
    raw_dir = REBUTTAL_LLM_OUTPUTS / experiment_id / "raw" / "learning"
    if not raw_dir.is_dir():
        return False
    return any(f.suffix == ".jsonl" for f in raw_dir.iterdir())


def negotiated_files(experiment_id: str) -> list[Path]:
    raw_dir = REBUTTAL_LLM_OUTPUTS / experiment_id / "raw" / "negotiated"
    if not raw_dir.is_dir():
        return []
    return sorted(raw_dir.glob("*.jsonl"))


def learning_files(experiment_id: str) -> list[Path]:
    raw_dir = REBUTTAL_LLM_OUTPUTS / experiment_id / "raw" / "learning"
    if not raw_dir.is_dir():
        return []
    return sorted(raw_dir.glob("*.jsonl"))


# ── High-level reader ─────────────────────────────────────────────────────


def read_experiment(experiment_id: str) -> tuple[list[dict], list[dict]]:
    """Read all data for an experiment.

    Returns:
        discuss_rows: list of normalized negotiated round records
        history_rows: list of normalized learning records
    """
    discuss_rows: list[dict] = []
    history_rows: list[dict] = []

    for fpath in negotiated_files(experiment_id):
        rows = read_negotiated_file(fpath, experiment_id=experiment_id)
        discuss_rows.extend(rows)

    for fpath in learning_files(experiment_id):
        rows = read_learning_file(fpath, experiment_id=experiment_id)
        history_rows.extend(rows)

    return discuss_rows, history_rows
