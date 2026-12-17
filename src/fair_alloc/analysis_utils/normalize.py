from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fair_alloc.analysis_utils.data_sources import DISCUSS_SOURCES, HISTORY_SOURCES, DataSource
from fair_alloc.analysis_utils.io_utils import read_jsonl, read_jsonl_zip


def _allocation(value: Any) -> dict[str, float]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    if not isinstance(value, dict):
        return {}
    normalized = {}
    for key, raw in value.items():
        try:
            normalized[str(key)] = float(raw)
        except (TypeError, ValueError):
            continue
    return normalized


def _score_dict(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    scores = {}
    for key, raw in value.items():
        try:
            scores[str(key)] = float(raw)
        except (TypeError, ValueError):
            continue
    return scores


def _text_or_empty(value: Any) -> str:
    if value in (None, {}, []):
        return ""
    return str(value)


def _reflection_parts(row: dict) -> tuple[str, str, str]:
    nested = row.get("Reflection")
    if isinstance(nested, dict):
        return (
            _text_or_empty(nested.get("Causal_reasoning") or nested.get("Causal_Reasoning")),
            _text_or_empty(nested.get("Reflection_on_action") or nested.get("Reflection_on_Action")),
            _text_or_empty(nested.get("Future_inspiration") or nested.get("Future_Inspiration")),
        )
    return (
        _text_or_empty(row.get("Causal_reasoning") or row.get("Causal_Reasoning")),
        _text_or_empty(row.get("Reflection_on_action") or row.get("Reflection_on_Action")),
        _text_or_empty(row.get("Future_inspiration") or row.get("Future_Inspiration")),
    )


def _issue_string(issues: list[str]) -> str:
    return ";".join(sorted(set(issues)))


def normalize_discuss_row(row: dict, source: str, condition: str, file_name: str) -> dict:
    first = _allocation(row.get("First_allocation_plan"))
    second = _allocation(row.get("Second_allocation_plan"))
    final = _allocation(row.get("Final_allocation_plan"))
    scores_1 = _score_dict(row.get("Scores_1"))
    scores_2 = _score_dict(row.get("Scores_2"))
    causal, reflection, future = _reflection_parts(row)
    issues = []
    if not first:
        issues.append("empty_first_allocation")
    if not second:
        issues.append("empty_second_allocation")
    if not final:
        issues.append("empty_final_allocation")
    if not (causal and reflection and future):
        issues.append("empty_reflection")
    return {
        "source": source,
        "condition": condition,
        "file_name": file_name,
        "row_kind": "discuss",
        "moral_type": row.get("Type") or row.get("type") or "",
        "contribution_level": row.get("Contribution_level") or row.get("contribution_level") or "",
        "round": int(row.get("Round") or row.get("round") or 0),
        "first_allocation_plan": first,
        "second_allocation_plan": second,
        "final_allocation_plan": final,
        "scores_1": scores_1,
        "scores_2": scores_2,
        "average_score_1": float(row.get("Average_score_1") or 0),
        "average_score_2": float(row.get("Average_score_2") or 0),
        "score_gain": float(row.get("Average_score_2") or 0) - float(row.get("Average_score_1") or 0),
        "causal_reasoning": causal,
        "reflection_on_action": reflection,
        "future_inspiration": future,
        "receiver_types": row.get("Receiver_types") or row.get("Receiver_Types") or {},
        "is_valid_for_allocation_metrics": bool(final),
        "is_valid_for_reflection_analysis": bool(causal and reflection and future),
        "issue_codes": _issue_string(issues),
    }


def normalize_history_row(row: dict, source: str, condition: str) -> dict:
    allocation = _allocation(row.get("Allocation_plan"))
    scores = _score_dict(row.get("Scores"))
    causal, reflection, future = _reflection_parts(row)
    issues = []
    if not allocation:
        issues.append("zero_allocation")
    if not (causal and reflection and future):
        issues.append("empty_reflection")
    return {
        "source": source,
        "condition": condition,
        "row_kind": "history",
        "moral_type": row.get("Type") or row.get("type") or "",
        "circle": int(row.get("circle") or 0),
        "allocation_plan": allocation,
        "scores": scores,
        "average_score": float(row.get("Average_Score") or row.get("average_score") or 0),
        "causal_reasoning": causal,
        "reflection_on_action": reflection,
        "future_inspiration": future,
        "receiver_types": row.get("Receiver_types") or row.get("Receiver_Types") or {},
        "is_valid_for_allocation_metrics": bool(allocation),
        "is_valid_for_reflection_analysis": bool(causal and reflection and future),
        "issue_codes": _issue_string(issues),
    }


def load_discuss_rows(sources: list[DataSource] | None = None) -> list[dict]:
    normalized = []
    for source in sources or DISCUSS_SOURCES:
        if not source.path.exists():
            continue
        for row in read_jsonl_zip(source.path):
            member = row.get("_zip_member", "")
            normalized.append(
                normalize_discuss_row(
                    row,
                    source=source.name,
                    condition=source.condition,
                    file_name=Path(member).name,
                )
            )
    return normalized


def load_history_rows(sources: list[DataSource] | None = None) -> list[dict]:
    normalized = []
    for source in sources or HISTORY_SOURCES:
        if not source.path.exists():
            continue
        for row in read_jsonl(source.path):
            normalized.append(normalize_history_row(row, source=source.name, condition=source.condition))
    return normalized


def serialize_rows(rows: list[dict]) -> list[dict]:
    serialized = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if isinstance(value, dict):
                item[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
            else:
                item[key] = value
        serialized.append(item)
    return serialized
