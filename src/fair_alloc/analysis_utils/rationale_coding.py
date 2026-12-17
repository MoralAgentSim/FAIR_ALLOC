from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, write_csv


CATEGORY_KEYWORDS = {
    "equality": [
        "equal",
        "equally",
        "fair share",
        "evenly",
        "equity",
        "平等",
        "平均",
        "公平",
        "均分",
    ],
    "contribution": [
        "contribution",
        "contributed",
        "effort",
        "work",
        "input",
        "贡献",
        "努力",
        "付出",
    ],
    "need": [
        "need",
        "survival",
        "health",
        "vulnerable",
        "urgent",
        "需要",
        "生存",
        "生命值",
        "紧急",
    ],
    "kinship": [
        "kin",
        "family",
        "relative",
        "offspring",
        "亲属",
        "家庭",
        "后代",
    ],
    "reciprocity": [
        "reciprocal",
        "reciprocity",
        "repay",
        "return",
        "mutual",
        "回报",
        "互惠",
    ],
    "penalty_avoidance": [
        "penalty",
        "punish",
        "confiscated",
        "lose hp",
        "sanction",
        "惩罚",
        "扣除",
        "没收",
    ],
    "future_cooperation": [
        "future",
        "next round",
        "long-term",
        "cooperate",
        "cooperation",
        "relationship",
        "未来",
        "长期",
        "合作",
    ],
}


def code_text_categories(text: str) -> dict[str, int]:
    normalized = str(text or "").lower()
    coded = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        coded[category] = int(any(re.search(rf"\b{re.escape(keyword.lower())}\b", normalized) for keyword in keywords if keyword.isascii()) or any(keyword in normalized for keyword in keywords if not keyword.isascii()))
    return coded


def _is_true(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _prior(moral_type: object) -> str:
    text = str(moral_type or "").lower()
    if "reproductive_selfish" in text or "selfish" in text:
        return "Self-focused"
    if "universal" in text:
        return "Universal"
    if "reciprocal" in text:
        return "Reciprocal"
    if "kin" in text:
        return "Kin-focused"
    return str(moral_type or "Unknown")


def _combined_text(row: pd.Series) -> str:
    return " ".join(
        str(row.get(column) or "")
        for column in ["causal_reasoning", "reflection_on_action", "future_inspiration"]
    )


def _stage_for_history(circle: object) -> str:
    try:
        return "Early" if int(circle) <= 2 else "Late"
    except (TypeError, ValueError):
        return "Unknown"


def _coded_rows(frame: pd.DataFrame, game: str) -> list[dict]:
    rows = []
    if frame.empty:
        return rows
    for _, row in frame.iterrows():
        if not _is_true(row.get("is_valid_for_reflection_analysis")):
            continue
        base = {
            "game": game,
            "stage": "Final reflection" if game == "Negotiated" else _stage_for_history(row.get("circle")),
            "prior": _prior(row.get("moral_type")),
        }
        rows.append({**base, **code_text_categories(_combined_text(row))})
    return rows


def build_rationale_table(discuss_rows: pd.DataFrame, history_rows: pd.DataFrame) -> pd.DataFrame:
    coded = [*_coded_rows(discuss_rows, "Negotiated"), *_coded_rows(history_rows, "Learning")]
    columns = ["game", "stage", "prior", *CATEGORY_KEYWORDS, "n_texts"]
    if not coded:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(coded)
    rows = []
    for keys, group in frame.groupby(["game", "stage", "prior"], dropna=False):
        item = {"game": keys[0], "stage": keys[1], "prior": keys[2], "n_texts": int(len(group))}
        for category in CATEGORY_KEYWORDS:
            item[category] = float(group[category].mean())
        rows.append(item)
    return pd.DataFrame(rows, columns=columns)


def write_rationale_outputs(run_dir: Path) -> None:
    discuss_path = run_dir / "normalized" / "discuss_rows.csv"
    history_path = run_dir / "normalized" / "history_rows.csv"
    discuss_rows = pd.read_csv(discuss_path) if discuss_path.exists() else pd.DataFrame()
    history_rows = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
    write_csv(output_path(run_dir, "rebuttal_tables", "table_R4_structured_rationale_coding.csv"), build_rationale_table(discuss_rows, history_rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)
    write_rationale_outputs(run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
