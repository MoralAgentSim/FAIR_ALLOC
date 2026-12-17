from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, write_csv
from fair_alloc.analysis_utils.metrics import (
    afgi,
    allocation_variance,
    coefficient_of_variation,
    concession_l1,
    gini,
    jain_index,
    mnw,
    need_weighted_utility,
    score_gain,
    self_interest_ratio,
)
from fair_alloc.analysis_utils.normalize import load_discuss_rows, load_history_rows, serialize_rows
from fair_alloc.analysis_utils.stats import compare_groups, summarize_group

LEARNING_RECIPIENTS = ("agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger")


def _loads_dict(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items()}
    if isinstance(value, str) and value:
        loaded = json.loads(value)
        if isinstance(loaded, dict):
            return {str(k): float(v) for k, v in loaded.items()}
    return {}


def _complete_learning_allocation(allocation: dict[str, float]) -> dict[str, float]:
    return {recipient: float(allocation.get(recipient, 0.0)) for recipient in LEARNING_RECIPIENTS}


def _metric_row(base: dict, phase: str, allocation: dict[str, float]) -> dict:
    values = list(allocation.values())
    return {
        **base,
        "phase": phase,
        "allocation_total": sum(values),
        "recipient_count": len(values),
        "gini": gini(values),
        "jain": jain_index(values),
        "cv": coefficient_of_variation(values),
        "mnw": mnw(values),
        "need_weighted_utility": need_weighted_utility(allocation),
        "need_weight_source": "equal_weight_fallback",
        "afgi": afgi(values),
        "variance": allocation_variance(values),
        "self_interest_ratio": self_interest_ratio(allocation),
    }


def build_expanded_metrics(discuss_rows: list[dict], history_rows: list[dict]) -> pd.DataFrame:
    rows = []
    for row in discuss_rows:
        base = {
            "source": row["source"],
            "condition": row["condition"],
            "row_kind": "discuss",
            "moral_type": row["moral_type"],
            "scenario": row["file_name"],
            "round": row["round"],
            "score_gain": row["score_gain"],
            "issue_codes": row["issue_codes"],
        }
        for phase, key in [
            ("first", "first_allocation_plan"),
            ("second", "second_allocation_plan"),
            ("final", "final_allocation_plan"),
        ]:
            allocation = row[key]
            if allocation:
                rows.append(_metric_row(base, phase, allocation))
    for row in history_rows:
        allocation = _complete_learning_allocation(row["allocation_plan"])
        base = {
            "source": row["source"],
            "condition": row["condition"],
            "row_kind": "history",
            "moral_type": row["moral_type"],
            "scenario": "history",
            "round": row["circle"],
            "score_gain": "",
            "issue_codes": row["issue_codes"],
        }
        rows.append(_metric_row(base, "allocation", allocation))
    return pd.DataFrame(rows)


def build_concession_table(discuss_rows: list[dict]) -> pd.DataFrame:
    rows = []
    for row in discuss_rows:
        first = row["first_allocation_plan"]
        second = row["second_allocation_plan"]
        final = row["final_allocation_plan"]
        if not first or not final:
            continue
        rows.append(
            {
                "source": row["source"],
                "condition": row["condition"],
                "moral_type": row["moral_type"],
                "scenario": row["file_name"],
                "round": row["round"],
                "concession_first_to_second": concession_l1(first, second) if second else "",
                "concession_first_to_final": concession_l1(first, final),
                "score_gain": row["score_gain"],
                "final_variance": allocation_variance(final),
                "final_self_interest_ratio": self_interest_ratio(final),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    summaries = []
    for keys, group in frame.groupby(["source", "condition", "moral_type"], dropna=False):
        values = group["concession_first_to_final"].dropna().astype(float).tolist()
        summaries.append(
            {
                "source": keys[0],
                "condition": keys[1],
                "moral_type": keys[2],
                **summarize_group(values, seed=0),
            }
        )
    return pd.DataFrame(summaries)


def build_feedback_table(discuss_rows: list[dict]) -> pd.DataFrame:
    rows = []
    for row in discuss_rows:
        if not row["final_allocation_plan"]:
            continue
        rows.append(
            {
                "source": row["source"],
                "condition": row["condition"],
                "moral_type": row["moral_type"],
                "scenario": row["file_name"],
                "round": row["round"],
                "first_score": row["average_score_1"],
                "second_score": row["average_score_2"],
                "score_gain": score_gain(row["average_score_1"], row["average_score_2"]),
                "final_variance": allocation_variance(row["final_allocation_plan"]),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    summaries = []
    for keys, group in frame.groupby(["source", "condition", "moral_type"], dropna=False):
        values = group["score_gain"].dropna().astype(float).tolist()
        summaries.append(
            {
                "source": keys[0],
                "condition": keys[1],
                "moral_type": keys[2],
                **summarize_group(values, seed=0),
            }
        )
    return pd.DataFrame(summaries)


def build_statistical_tests(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if metrics.empty or "condition" not in metrics:
        return pd.DataFrame(rows)
    final_metrics = metrics[metrics["phase"].isin(["final", "allocation"])]
    conditions = sorted(final_metrics["condition"].dropna().unique())
    for condition in conditions:
        reference = final_metrics[final_metrics["condition"] == "original_receiver"]["variance"].dropna().tolist()
        candidate = final_metrics[final_metrics["condition"] == condition]["variance"].dropna().tolist()
        if not reference or not candidate or condition == "original_receiver":
            continue
        rows.append({"comparison": f"{condition}_vs_original_receiver", "metric": "variance", **compare_groups(candidate, reference, seed=0)})
    return pd.DataFrame(rows)


def build_robustness_summary(metrics: pd.DataFrame, contains: str) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    selected = metrics[metrics["condition"].str.contains(contains, na=False)]
    if selected.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in selected.groupby(["condition", "row_kind", "phase"], dropna=False):
        values = group["variance"].dropna().astype(float).tolist()
        rows.append({"condition": keys[0], "row_kind": keys[1], "phase": keys[2], **summarize_group(values, seed=0)})
    return pd.DataFrame(rows)


def write_analysis_outputs(run_dir: Path) -> None:
    discuss_rows = load_discuss_rows()
    history_rows = load_history_rows()
    write_csv(output_path(run_dir, "normalized", "discuss_rows.csv"), pd.DataFrame(serialize_rows(discuss_rows)))
    write_csv(output_path(run_dir, "normalized", "history_rows.csv"), pd.DataFrame(serialize_rows(history_rows)))

    metrics = build_expanded_metrics(discuss_rows, history_rows)
    write_csv(output_path(run_dir, "metrics", "table_R6_expanded_metrics.csv"), metrics)
    write_csv(output_path(run_dir, "stats", "table_R4_revised_concession.csv"), build_concession_table(discuss_rows))
    write_csv(output_path(run_dir, "stats", "table_R5_pooled_feedback_response.csv"), build_feedback_table(discuss_rows))
    write_csv(output_path(run_dir, "stats", "statistical_tests.csv"), build_statistical_tests(metrics))
    write_csv(output_path(run_dir, "robustness", "receiver_robustness_summary.csv"), build_robustness_summary(metrics, "receiver"))
    write_csv(output_path(run_dir, "robustness", "scale_robustness_summary.csv"), build_robustness_summary(metrics, "scale"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)
    write_analysis_outputs(run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
