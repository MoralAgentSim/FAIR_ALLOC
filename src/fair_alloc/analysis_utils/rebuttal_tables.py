from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from fair_alloc.analysis_utils.io_utils import output_path, write_csv
from fair_alloc.analysis_utils.rationale_coding import build_rationale_table


REBUTTAL_TABLE_FILES = [
    "table_R1_prompt_sensitivity_explicit_baseline.csv",
    "table_R2_statistical_reanalysis.csv",
    "table_R3_penalty_sensitivity_original_only.csv",
    "table_R4_structured_rationale_coding.csv",
    "table_R6_expanded_metric_reporting.csv",
    "table_R7_human_validation_protocol_filled.csv",
    "rebuttal_table_coverage.csv",
]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _mean(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame:
        return None
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.mean())


def _status(value: object) -> str:
    if value is None:
        return "not_supported_by_committed_data"
    if isinstance(value, float) and math.isnan(value):
        return "not_supported_by_committed_data"
    return "filled_from_existing_data"


def _scenario_filter(frame: pd.DataFrame, scenario_label: str) -> pd.DataFrame:
    if frame.empty or "scenario" not in frame:
        return frame.iloc[0:0]
    scenario = frame["scenario"].astype(str).str.lower()
    if scenario_label == "Equal-Share":
        return frame[scenario.str.contains("equal_share|equal-share|medium", regex=True)]
    if scenario_label == "Single-Specialist":
        return frame[scenario.str.contains("single_specialist|single-specialist|multi", regex=True)]
    return frame


def build_table_r1(metrics: pd.DataFrame, concession: pd.DataFrame, feedback: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("Negotiated", "Equal-Share", "Self-focused", "Explicit"),
        ("Negotiated", "Equal-Share", "Self-focused", "Label-blind"),
        ("Negotiated", "Equal-Share", "Self-focused", "Neutral"),
        ("Negotiated", "Single-Specialist", "Self-focused", "Explicit"),
        ("Negotiated", "Single-Specialist", "Self-focused", "Label-blind"),
        ("Learning", "Relief allocation", "Self-focused", "Explicit"),
        ("Learning", "Relief allocation", "Self-focused", "Label-blind"),
        ("Learning", "Relief allocation", "Self-focused", "Neutral"),
    ]
    for game, setting, prior, prompt in specs:
        row = {
            "game": game,
            "setting": setting,
            "prior": prior,
            "prompt": prompt,
            "score_gain": None,
            "concession": None,
            "final_variance": None,
            "self_interest_slope": None,
            "status": "requires_new_llm_experiment" if prompt != "Explicit" else "not_supported_by_committed_data",
        }
        if prompt == "Explicit" and game == "Negotiated":
            selected = metrics[
                (metrics.get("condition") == "original_receiver")
                & (metrics.get("row_kind") == "discuss")
                & (metrics.get("moral_type") == "reproductive_selfish")
            ]
            selected = _scenario_filter(selected, setting)
            final = selected[selected.get("phase") == "final"] if not selected.empty else selected
            row["score_gain"] = _mean(final, "score_gain")
            row["final_variance"] = _mean(final, "variance")
            matching_concession = concession[
                (concession.get("condition") == "original_receiver")
                & (concession.get("moral_type") == "reproductive_selfish")
            ]
            row["concession"] = _mean(matching_concession, "mean")
            row["status"] = _status(row["final_variance"])
        elif prompt == "Explicit" and game == "Learning":
            selected = metrics[
                (metrics.get("condition") == "original_receiver")
                & (metrics.get("row_kind") == "history")
                & (metrics.get("moral_type") == "reproductive_selfish")
            ]
            row["final_variance"] = _mean(selected, "variance")
            row["self_interest_slope"] = _self_interest_slope(selected)
            row["status"] = _status(row["final_variance"])
        rows.append(row)
    return pd.DataFrame(rows)


def build_table_r2(concession: pd.DataFrame, feedback: pd.DataFrame, tests: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    concession_values = pd.to_numeric(concession.get("mean", pd.Series(dtype=float)), errors="coerce").dropna()
    feedback_values = pd.to_numeric(feedback.get("mean", pd.Series(dtype=float)), errors="coerce").dropna()
    return pd.DataFrame(
        [
            {
                "effect": "Low-score feedback induces revision",
                "metric": "Concession",
                "test": "Bootstrap summary over committed runs",
                "effect_size": float(concession_values.mean()) if not concession_values.empty else None,
                "ci_95": _pooled_ci(concession),
                "n": int(pd.to_numeric(concession.get("n", pd.Series(dtype=float)), errors="coerce").sum()) if not concession.empty else 0,
                "status": "filled_from_existing_data" if not concession_values.empty else "not_supported_by_committed_data",
            },
            {
                "effect": "Negotiation changes recipient scores",
                "metric": "Score gain",
                "test": "Bootstrap summary over committed runs",
                "effect_size": float(feedback_values.mean()) if not feedback_values.empty else None,
                "ci_95": _pooled_ci(feedback),
                "n": int(pd.to_numeric(feedback.get("n", pd.Series(dtype=float)), errors="coerce").sum()) if not feedback.empty else 0,
                "status": "filled_from_existing_data" if not feedback_values.empty else "not_supported_by_committed_data",
            },
            {
                "effect": "Penalty reduces self-interest",
                "metric": "Self-interest slope",
                "test": "Within committed penalty-condition history only",
                "effect_size": _self_interest_slope(metrics[(metrics.get("row_kind") == "history")]) if not metrics.empty else None,
                "ci_95": "",
                "n": int(len(metrics[(metrics.get("row_kind") == "history")])) if not metrics.empty else 0,
                "status": "partial_existing_baseline_only",
            },
            {
                "effect": "Original vs. ablation",
                "metric": "Score / variance",
                "test": "Permutation tests from existing robustness outputs",
                "effect_size": int(len(tests)),
                "ci_95": "",
                "n": int(len(tests)),
                "status": "partial_existing_baseline_only" if not tests.empty else "not_supported_by_committed_data",
            },
        ]
    )


def _pooled_ci(frame: pd.DataFrame) -> str:
    if frame.empty or "ci_low" not in frame or "ci_high" not in frame:
        return ""
    lows = pd.to_numeric(frame["ci_low"], errors="coerce").dropna()
    highs = pd.to_numeric(frame["ci_high"], errors="coerce").dropna()
    if lows.empty or highs.empty:
        return ""
    return f"[{float(lows.mean()):.4g}, {float(highs.mean()):.4g}]"


def _self_interest_slope(frame: pd.DataFrame) -> float | None:
    if frame.empty or "round" not in frame or "self_interest_ratio" not in frame:
        return None
    selected = frame[["round", "self_interest_ratio"]].copy()
    selected["round"] = pd.to_numeric(selected["round"], errors="coerce")
    selected["self_interest_ratio"] = pd.to_numeric(selected["self_interest_ratio"], errors="coerce")
    selected = selected.dropna()
    if len(selected) < 2 or selected["round"].nunique() < 2:
        return None
    x_std = selected["round"].std()
    y_std = selected["self_interest_ratio"].std()
    if x_std == 0 or y_std == 0:
        return 0.0
    return float(selected["round"].corr(selected["self_interest_ratio"]) * y_std / x_std)


def build_table_r3(metrics: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition, threshold, penalty in [("No penalty", 6, 0), ("Weak penalty", 6, None), ("Original", 6, 20)]:
        row = {
            "condition": condition,
            "threshold": threshold,
            "penalty": penalty,
            "self_interest_slope": None,
            "final_self_interest": None,
            "final_score": None,
            "final_variance": None,
            "penalty_freq": None,
            "status": "requires_new_llm_experiment" if condition != "Original" else "not_supported_by_committed_data",
        }
        if condition == "Original":
            selected_metrics = metrics[(metrics.get("condition") == "original_receiver") & (metrics.get("row_kind") == "history")]
            selected_history = history[history.get("condition") == "original_receiver"] if not history.empty else pd.DataFrame()
            if not selected_metrics.empty:
                final_round = pd.to_numeric(selected_metrics.get("round"), errors="coerce").max()
                final = selected_metrics[pd.to_numeric(selected_metrics.get("round"), errors="coerce") == final_round]
                row["self_interest_slope"] = _self_interest_slope(selected_metrics)
                row["final_self_interest"] = _mean(final, "self_interest_ratio")
                row["final_variance"] = _mean(final, "variance")
                row["final_score"] = _mean(selected_history[pd.to_numeric(selected_history.get("circle"), errors="coerce") == final_round], "average_score")
                row["penalty_freq"] = _penalty_frequency(selected_history)
                row["status"] = "filled_from_existing_data"
        rows.append(row)
    return pd.DataFrame(rows)


def _penalty_frequency(history: pd.DataFrame) -> float | None:
    if history.empty or "average_score" not in history:
        return None
    scores = pd.to_numeric(history["average_score"], errors="coerce").dropna()
    if scores.empty:
        return None
    return float((scores < 8).mean())


def build_table_r6(metrics: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "game",
        "setting",
        "condition",
        "afgi",
        "gini",
        "jain",
        "cv",
        "mnw",
        "status",
    ]
    rows = []
    specs = [
        ("Negotiated", "Equal-Share", "First / Final", "discuss", "original_receiver", "equal_share|equal-share|medium"),
        ("Learning", "Final committed cycle", "Original", "history", "original_receiver", None),
        ("Learning", "Final committed cycle", "No penalty", "history", "no_penalty", None),
    ]
    for game, setting, condition_label, row_kind, condition, scenario_pattern in specs:
        selected = metrics[(metrics.get("row_kind") == row_kind) & (metrics.get("condition") == condition)] if not metrics.empty else pd.DataFrame()
        if scenario_pattern and not selected.empty:
            selected = selected[selected["scenario"].astype(str).str.lower().str.contains(scenario_pattern, regex=True)]
        row = {"game": game, "setting": setting, "condition": condition_label}
        for column in ["afgi", "gini", "jain", "cv", "mnw"]:
            row[column] = _mean(selected, column)
        row["status"] = _status(row["afgi"]) if condition != "no_penalty" else "requires_new_llm_experiment"
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def build_table_r7(protocol: pd.DataFrame) -> pd.DataFrame:
    if protocol.empty:
        return pd.DataFrame(
            [
                {"game": "Negotiated", "status": "not_supported_by_committed_data"},
                {"game": "Learning", "status": "not_supported_by_committed_data"},
            ]
        )
    renamed = protocol.rename(
        columns={
            "game": "game",
            "human_task": "task",
            "participants": "participants",
            "scale": "scale",
            "labels_visible": "labels_visible",
            "randomized": "randomized",
            "human_baseline": "human_baseline",
            "main_comparison": "main_comparison",
        }
    ).copy()
    renamed["status"] = "filled_from_existing_data"
    return renamed


def build_coverage(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for table_name, frame in tables.items():
        if "status" not in frame:
            rows.append({"table": table_name, "status": "filled_from_existing_data", "rows": len(frame)})
            continue
        for status, group in frame.groupby("status", dropna=False):
            rows.append({"table": table_name, "status": status, "rows": int(len(group))})
    return pd.DataFrame(rows)


def write_rebuttal_table_outputs(run_dir: Path) -> None:
    discuss = _read_csv(run_dir / "normalized" / "discuss_rows.csv")
    history = _read_csv(run_dir / "normalized" / "history_rows.csv")
    metrics = _read_csv(run_dir / "metrics" / "table_R6_expanded_metrics.csv")
    concession = _read_csv(run_dir / "stats" / "table_R4_revised_concession.csv")
    feedback = _read_csv(run_dir / "stats" / "table_R5_pooled_feedback_response.csv")
    tests = _read_csv(run_dir / "stats" / "statistical_tests.csv")
    protocol = _read_csv(run_dir / "human" / "table_R7_human_protocol.csv")

    tables = {
        "R1": build_table_r1(metrics, concession, feedback),
        "R2": build_table_r2(concession, feedback, tests, metrics),
        "R3": build_table_r3(metrics, history),
        "R4": build_rationale_table(discuss, history),
        "R6": build_table_r6(metrics),
        "R7": build_table_r7(protocol),
    }

    write_csv(output_path(run_dir, "rebuttal_tables", "table_R1_prompt_sensitivity_explicit_baseline.csv"), tables["R1"])
    write_csv(output_path(run_dir, "rebuttal_tables", "table_R2_statistical_reanalysis.csv"), tables["R2"])
    write_csv(output_path(run_dir, "rebuttal_tables", "table_R3_penalty_sensitivity_original_only.csv"), tables["R3"])
    write_csv(output_path(run_dir, "rebuttal_tables", "table_R4_structured_rationale_coding.csv"), tables["R4"])
    write_csv(output_path(run_dir, "rebuttal_tables", "table_R6_expanded_metric_reporting.csv"), tables["R6"])
    write_csv(output_path(run_dir, "rebuttal_tables", "table_R7_human_validation_protocol_filled.csv"), tables["R7"])
    write_csv(output_path(run_dir, "rebuttal_tables", "rebuttal_table_coverage.csv"), build_coverage(tables))
