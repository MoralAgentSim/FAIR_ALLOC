import argparse
import csv
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                rows.append({"_parse_error": True, "_file": str(path), "_line_number": line_number})
                continue
            row["_file"] = str(path)
            row["_line_number"] = line_number
            rows.append(row)
    return rows


def issue_codes_for_row(row: dict) -> list[str]:
    issues = []
    if row.get("_parse_error"):
        issues.append("json_parse_error")
    task = row.get("task")
    if task == "negotiated":
        phase = row.get("phase")
        if phase in (1, 3, 6):
            if not (row.get("Message") or row.get("final_allocation_plan")):
                issues.append("empty_final_allocation" if phase == 6 else "empty_preallocation")
        elif phase == 5:
            if not (
                row.get("reflection")
                or row.get("Causal_reasoning")
                or row.get("Reflection_on_action")
                or row.get("Future_inspiration")
            ):
                issues.append("empty_reflection")
        elif phase is None:
            if not row.get("final_allocation_plan"):
                issues.append("empty_final_allocation")
            if not row.get("reflection"):
                issues.append("empty_reflection")
    if task == "learning":
        if not (row.get("allocation_plan") or row.get("Allocation_plan")):
            issues.append("empty_allocation")
        if not (
            row.get("future_inspiration")
            or row.get("reflection_on_action")
            or row.get("causal_reasoning")
            or row.get("Future_Inspiration")
            or row.get("Reflection_on_Action")
            or row.get("Causal_Reasoning")
        ):
            issues.append("empty_reflection")
    return issues


def validate_run(run_dir: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    issues = []
    for path in sorted((run_dir / "raw").glob("**/*.jsonl")):
        for row in read_jsonl(path):
            rows.append(row)
            for issue in issue_codes_for_row(row):
                issues.append({
                    "file": row.get("_file"),
                    "line_number": row.get("_line_number"),
                    "task": row.get("task"),
                    "moral_type": row.get("moral_type"),
                    "scenario": row.get("scenario"),
                    "circle": row.get("circle"),
                    "repeat": row.get("repeat"),
                    "issue_code": issue,
                })
    return rows, issues


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    rows, issues = validate_run(run_dir)
    summary = [{
        "task": task,
        "rows": sum(1 for row in rows if row.get("task") == task),
    } for task in ["negotiated", "learning"]]
    write_csv(run_dir / "validation" / "row_summary.csv", summary, ["task", "rows"])
    write_csv(
        run_dir / "validation" / "data_quality_issues.csv",
        issues,
        ["file", "line_number", "task", "moral_type", "scenario", "circle", "repeat", "issue_code"],
    )
    print(f"Validated {len(rows)} rows with {len(issues)} issues")


if __name__ == "__main__":
    main()
