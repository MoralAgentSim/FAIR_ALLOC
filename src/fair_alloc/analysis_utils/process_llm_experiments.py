"""
Process all LLM experiment outputs from data/raw_logs/.

Reads raw multi-phase JSONL, normalizes, computes metrics, and writes
per-experiment output to rebuttal_analysis_outputs/llm_experiments/<exp_id>/.

Usage:
    # Process all experiments
    uv run python -m fair_alloc.analysis_utils.process_llm_experiments

    # Process a single experiment
    uv run python -m fair_alloc.analysis_utils.process_llm_experiments \
        --experiment-id rebuttal-llm-v1-original-gpt4o

    # List available experiments without processing
    uv run python -m fair_alloc.analysis_utils.process_llm_experiments --list
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fair_alloc.analysis_utils.analyze_existing import (
    build_concession_table,
    build_expanded_metrics,
    build_feedback_table,
)
from fair_alloc.analysis_utils.io_utils import write_csv
from fair_alloc.analysis_utils.llm_experiment_reader import (
    discover_experiments,
    has_learning,
    has_negotiated,
    read_experiment,
)

OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "data/rebuttal_analysis_outputs" / "llm_experiments"


def process_experiment(experiment_id: str, force: bool = False) -> Path:
    """Process a single experiment: read, normalize, compute metrics, write.

    Returns path to experiment output directory.
    """
    exp_dir = OUTPUT_ROOT / experiment_id
    if exp_dir.exists() and not force:
        # Already processed — skip
        return exp_dir

    discuss_rows, history_rows = read_experiment(experiment_id)

    # Write normalized rows as JSONL (more robust than CSV for dict fields)
    _write_jsonl(exp_dir / "normalized" / "discuss_rows.jsonl", discuss_rows)
    _write_jsonl(exp_dir / "normalized" / "history_rows.jsonl", history_rows)

    # Compute and write metrics
    if discuss_rows or history_rows:
        metrics = build_expanded_metrics(discuss_rows, history_rows)
        if not metrics.empty:
            write_csv(exp_dir / "metrics" / "table_R6_expanded_metrics.csv", metrics)

        if discuss_rows:
            concession = build_concession_table(discuss_rows)
            if not concession.empty:
                write_csv(exp_dir / "stats" / "table_R4_revised_concession.csv", concession)

            feedback = build_feedback_table(discuss_rows)
            if not feedback.empty:
                write_csv(exp_dir / "stats" / "table_R5_pooled_feedback_response.csv", feedback)

    # Write summary
    _write_summary(exp_dir / "_summary.json", experiment_id, discuss_rows, history_rows)

    return exp_dir


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_summary(path: Path, experiment_id: str, discuss: list[dict], history: list[dict]) -> None:
    summary = {
        "experiment_id": experiment_id,
        "negotiated_rounds": len(discuss),
        "learning_records": len(history),
        "moral_types_negotiated": sorted(set(r["moral_type"] for r in discuss if r["moral_type"])),
        "moral_types_learning": sorted(set(r["moral_type"] for r in history if r["moral_type"])),
        "prompt_variant": discuss[0]["prompt_variant"] if discuss else (history[0]["prompt_variant"] if history else ""),
        "chat_model": discuss[0]["chat_model"] if discuss else (history[0]["chat_model"] if history else ""),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def process_all(force: bool = False) -> list[Path]:
    """Process all discovered experiments. Returns list of output dirs."""
    experiment_ids = discover_experiments()
    print(f"Found {len(experiment_ids)} experiments to process")
    dirs = []
    for exp_id in experiment_ids:
        print(f"  Processing {exp_id}...", end=" ", flush=True)
        try:
            d = process_experiment(exp_id, force=force)
            print(f"OK ({d})")
            dirs.append(d)
        except Exception as e:
            print(f"ERROR: {e}")
    return dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Process LLM experiment outputs")
    parser.add_argument("--experiment-id", help="Process a single experiment ID")
    parser.add_argument("--list", action="store_true", help="List available experiments")
    parser.add_argument("--force", action="store_true", help="Re-process even if output exists")
    args = parser.parse_args()

    if args.list:
        for exp_id in discover_experiments():
            tasks = []
            if has_negotiated(exp_id):
                tasks.append("negotiated")
            if has_learning(exp_id):
                tasks.append("learning")
            print(f"  {exp_id}  [{', '.join(tasks)}]")
        return

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.experiment_id:
        process_experiment(args.experiment_id, force=args.force)
    else:
        process_all(force=args.force)


if __name__ == "__main__":
    main()
