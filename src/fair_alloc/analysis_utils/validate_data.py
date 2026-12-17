from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from fair_alloc.analysis_utils.data_sources import DISCUSS_SOURCES, HISTORY_SOURCES, all_sources
from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, read_jsonl, read_jsonl_zip, write_csv, zip_jsonl_inventory
from fair_alloc.analysis_utils.normalize import load_discuss_rows, load_history_rows


EXPECTED_MORAL_TYPES = {
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish",
}


def _short_combo_from_file(file_name: str) -> tuple[str, str]:
    base = file_name.removeprefix("log_").removesuffix(".jsonl").removesuffix("_10agents")
    parts = base.split("_")
    if len(parts) < 2:
        return (base, "")
    return (parts[0], parts[1])


def inventory_rows() -> pd.DataFrame:
    rows = []
    for source in all_sources():
        exists = source.path.exists()
        file_count = 1 if exists and source.kind == "history_jsonl" else 0
        row_count = 0
        if exists and source.kind == "discuss_zip":
            inventory = zip_jsonl_inventory(source.path)
            file_count = len(inventory)
            row_count = sum(item["row_count"] for item in inventory)
        elif exists and source.kind == "history_jsonl":
            row_count = len(read_jsonl(source.path))
        rows.append(
            {
                "source": source.name,
                "kind": source.kind,
                "condition": source.condition,
                "path": str(source.path),
                "exists": exists,
                "file_count": file_count,
                "row_count": row_count,
                "expected_files": source.expected_files,
                "expected_rows": source.expected_rows,
            }
        )
    return pd.DataFrame(rows)


def quality_issues() -> pd.DataFrame:
    issues = []
    for source in DISCUSS_SOURCES:
        if not source.path.exists():
            issues.append({"source": source.name, "issue_code": "missing_source", "details": str(source.path)})
            continue
        member_counts = Counter()
        for raw in read_jsonl_zip(source.path):
            file_name = Path(raw.get("_zip_member", "")).name
            member_counts[file_name] += 1
        for file_name, count in sorted(member_counts.items()):
            if source.expected_rows_per_file and count != source.expected_rows_per_file:
                issues.append({"source": source.name, "file_name": file_name, "issue_code": "unexpected_row_count", "details": str(count)})
        rows = [row for row in load_discuss_rows([source])]
        rounds_by_file = defaultdict(list)
        for row in rows:
            file_name = row["file_name"]
            rounds_by_file[file_name].append(row["round"])
            for code in filter(None, row["issue_codes"].split(";")):
                issues.append({"source": source.name, "file_name": file_name, "round": row["round"], "issue_code": code, "details": ""})
        for file_name, rounds in sorted(rounds_by_file.items()):
            duplicates = [round_id for round_id, count in Counter(rounds).items() if count > 1]
            for duplicate in duplicates:
                issues.append({"source": source.name, "file_name": file_name, "round": duplicate, "issue_code": "duplicate_round", "details": str(rounds)})
    for source in HISTORY_SOURCES:
        if not source.path.exists():
            issues.append({"source": source.name, "issue_code": "missing_source", "details": str(source.path)})
            continue
        rows = load_history_rows([source])
        pairs = {(row["circle"], row["moral_type"]) for row in rows}
        if source.expected_rows and len(rows) != source.expected_rows:
            issues.append({"source": source.name, "issue_code": "unexpected_row_count", "details": str(len(rows))})
        if source.expected_rows == 20:
            expected = {(circle, moral_type) for circle in range(1, 6) for moral_type in EXPECTED_MORAL_TYPES}
            for missing in sorted(expected - pairs):
                issues.append({"source": source.name, "issue_code": "missing_circle_type", "details": str(missing)})
        for row in rows:
            for code in filter(None, row["issue_codes"].split(";")):
                issues.append({"source": source.name, "circle": row["circle"], "moral_type": row["moral_type"], "issue_code": code, "details": ""})
    return pd.DataFrame(issues)


def completeness_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    discuss = []
    for source in DISCUSS_SOURCES:
        if not source.path.exists():
            continue
        counts = Counter()
        for row in load_discuss_rows([source]):
            combo = _short_combo_from_file(row["file_name"])
            counts[combo] += 1
        for (moral_short, scenario_short), count in sorted(counts.items()):
            discuss.append(
                {
                    "source": source.name,
                    "condition": source.condition,
                    "moral_short": moral_short,
                    "scenario_short": scenario_short,
                    "rows": count,
                    "expected_rows": source.expected_rows_per_file or "",
                    "is_complete": count == source.expected_rows_per_file if source.expected_rows_per_file else "",
                }
            )
    history = []
    for source in HISTORY_SOURCES:
        if not source.path.exists():
            continue
        rows = load_history_rows([source])
        history.append(
            {
                "source": source.name,
                "condition": source.condition,
                "rows": len(rows),
                "expected_rows": source.expected_rows or "",
                "is_complete": len(rows) == source.expected_rows if source.expected_rows else "",
            }
        )
    receiver = pd.DataFrame([row for row in discuss if "receiver" in row["condition"]] + [row for row in history if "receiver" in row["condition"]])
    scale = pd.DataFrame([row for row in discuss if "scale" in row["condition"]] + [row for row in history if "scale" in row["condition"]])
    return receiver, scale


def cleaning_decisions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"issue_code": "empty_final_allocation", "default_action": "exclude_from_allocation_metrics", "preserve_in_normalized_rows": True},
            {"issue_code": "zero_allocation", "default_action": "include_as_zero_recipient_allocation", "preserve_in_normalized_rows": True},
            {"issue_code": "empty_reflection", "default_action": "exclude_from_reflection_analysis", "preserve_in_normalized_rows": True},
            {"issue_code": "duplicate_round", "default_action": "first_5_rounds_for_summary", "preserve_in_normalized_rows": True},
            {"issue_code": "unexpected_row_count", "default_action": "report_and_mark_condition", "preserve_in_normalized_rows": True},
        ]
    )


def collect_validation_outputs() -> dict[str, pd.DataFrame]:
    receiver, scale = completeness_tables()
    return {
        "data_inventory": inventory_rows(),
        "data_quality_issues": quality_issues(),
        "cleaning_decisions": cleaning_decisions(),
        "receiver_robustness_completeness": receiver,
        "scale_robustness_completeness": scale,
    }


def write_validation_outputs(run_dir: Path) -> None:
    outputs = collect_validation_outputs()
    for name, frame in outputs.items():
        write_csv(output_path(run_dir, "validation", f"{name}.csv"), frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)
    write_validation_outputs(run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
