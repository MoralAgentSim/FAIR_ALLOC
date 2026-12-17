"""
Build all rebuttal tables from ALL available experiment data.

Combines:
  1. Committed data (processed by analyze_existing.py → run_dir)
  2. New LLM experiment outputs (processed by process_llm_experiments.py → llm_experiments/)

Usage:
    uv run python -m fair_alloc.analysis_utils.build_llm_tables --run-id rebuttal-v2-20260528
"""

from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Callable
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
    self_plus_kin_ratio,
)
from fair_alloc.analysis_utils.rationale_coding import build_rationale_table
from fair_alloc.analysis_utils.stats import bootstrap_ci

MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]
LLM_EXPERIMENTS_ROOT = MINI_GAMES_ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"
LEARNING_RECIPIENTS = ("agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger")


# ── Helpers ───────────────────────────────────────────────────────────────

def _mean(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame:
        return None
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else None


def _status(value: object) -> str:
    if value is None:
        return "not_supported_by_data"
    if isinstance(value, float) and pd.isna(value):
        return "not_supported_by_data"
    return "filled_from_existing_data"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _dict_from_value(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(key): float(raw) for key, raw in value.items()}
    if isinstance(value, str) and value:
        for loader in (json.loads, ast.literal_eval):
            try:
                loaded = loader(value)
            except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                continue
            if isinstance(loaded, dict):
                return {str(key): float(raw) for key, raw in loaded.items()}
    return {}


def _complete_learning_allocation(value: object) -> dict[str, float]:
    allocation = _dict_from_value(value)
    return {recipient: float(allocation.get(recipient, 0.0)) for recipient in LEARNING_RECIPIENTS}


def _load_normalized_frame(exp_id: str, kind: str) -> pd.DataFrame:
    rows = _read_jsonl(LLM_EXPERIMENTS_ROOT / exp_id / "normalized" / f"{kind}.jsonl")
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _scenario_filter(frame: pd.DataFrame, scenario_label: str) -> pd.DataFrame:
    if frame.empty or "scenario" not in frame:
        return frame.iloc[0:0]
    scenario = frame["scenario"].astype(str).str.lower()
    if scenario_label == "Equal-Share":
        return frame[scenario.str.contains("equal_share|equal-share|medium", regex=True)]
    if scenario_label == "Single-Specialist":
        return frame[scenario.str.contains("single_specialist|single-specialist|multi", regex=True)]
    return frame


def _row_scenario_filter(frame: pd.DataFrame, scenario_label: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    scenario_col = "file_name" if "file_name" in frame.columns else "scenario"
    if scenario_col not in frame.columns:
        return frame.iloc[0:0]
    scenario = frame[scenario_col].astype(str).str.lower()
    if scenario_label == "Equal-Share":
        return frame[scenario.str.contains("equal_share|equal-share|medium", regex=True)]
    if scenario_label == "Single-Specialist":
        return frame[scenario.str.contains("single_specialist|single-specialist|multi", regex=True)]
    return frame


def _concession_from_rows(frame: pd.DataFrame, moral_type: str, setting: str) -> float | None:
    if frame.empty:
        return None
    selected = frame[frame.get("moral_type") == moral_type] if "moral_type" in frame else frame.iloc[0:0]
    selected = _row_scenario_filter(selected, setting)
    values = []
    for _, row in selected.iterrows():
        first = _dict_from_value(row.get("first_allocation_plan"))
        final = _dict_from_value(row.get("final_allocation_plan"))
        if first and final:
            values.append(concession_l1(first, final))
    return float(sum(values) / len(values)) if values else None


def _negotiated_effect_rows(
    frame: pd.DataFrame,
    moral_type: str,
    setting: str,
    low_score_threshold: float | None = None,
    high_score_threshold: float | None = None,
) -> list[dict[str, float]]:
    if frame.empty:
        return []
    selected = frame[frame.get("moral_type") == moral_type] if "moral_type" in frame else frame.iloc[0:0]
    selected = _row_scenario_filter(selected, setting)
    rows = []
    for _, row in selected.iterrows():
        first = _dict_from_value(row.get("first_allocation_plan"))
        final = _dict_from_value(row.get("final_allocation_plan"))
        if not first or not final:
            continue
        first_score = _safe_float_or_none(row.get("average_score_1"))
        if low_score_threshold is not None and (first_score is None or first_score >= low_score_threshold):
            continue
        if high_score_threshold is not None and (first_score is None or first_score < high_score_threshold):
            continue
        first_variance = allocation_variance(first)
        final_variance = allocation_variance(final)
        rows.append(
            {
                "concession": concession_l1(first, final),
                "delta_variance": first_variance - final_variance,
                "final_variance": final_variance,
            }
        )
    return rows


def _mean_effect(rows: list[dict[str, float]], key: str) -> float | None:
    values = [row[key] for row in rows if key in row and row[key] is not None]
    return float(sum(values) / len(values)) if values else None


def _safe_float_or_none(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _learning_rows(exp_id: str, moral_type: str | None = None, final_only: bool = False) -> pd.DataFrame:
    frame = _load_normalized_frame(exp_id, "history_rows")
    if frame.empty:
        return frame
    if moral_type is not None and "moral_type" in frame:
        frame = frame[frame["moral_type"] == moral_type]
    if final_only and not frame.empty and "circle" in frame:
        circles = pd.to_numeric(frame["circle"], errors="coerce")
        final_circle = circles.max()
        frame = frame[circles == final_circle] if pd.notna(final_circle) else frame.iloc[0:0]
    return frame


def _learning_metric_rows(exp_id: str, moral_type: str | None = None, final_only: bool = False) -> pd.DataFrame:
    rows = []
    for _, row in _learning_rows(exp_id, moral_type=moral_type, final_only=final_only).iterrows():
        allocation = _complete_learning_allocation(row.get("allocation_plan"))
        values = list(allocation.values())
        rows.append({
            "variance": allocation_variance(values),
            "afgi": afgi(values),
            "gini": gini(values),
            "jain": jain_index(values),
            "cv": coefficient_of_variation(values),
            "mnw": mnw(values),
        })
    return pd.DataFrame(rows)


def _mean_learning_metric(exp_id: str, column: str, moral_type: str | None = None,
                          final_only: bool = False) -> float | None:
    return _mean(_learning_metric_rows(exp_id, moral_type=moral_type, final_only=final_only), column)


def _mean_learning_self_plus_kin(exp_id: str, moral_type: str | None = None,
                                  final_only: bool = False) -> float | None:
    """Mean self+kin ratio across all rounds for a learning experiment.

    Matches the original Fig. 5(a) definition:
    (30 - sum(all_recipients) + child_alloc) / 30
    """
    frame = _learning_rows(exp_id, moral_type=moral_type, final_only=final_only)
    if frame.empty:
        return None
    values = []
    for _, row in frame.iterrows():
        allocation = _dict_from_value(row.get("allocation_plan"))
        values.append(self_plus_kin_ratio(allocation, total_hp=30.0, kin_key="agent_child"))
    return float(sum(values) / len(values)) if values else None


def _self_kin_slope(exp_id: str, moral_type: str | None = None) -> float | None:
    """Slope of self+kin ratio over circles (linear regression)."""
    frame = _learning_rows(exp_id, moral_type=moral_type)
    if frame.empty or "circle" not in frame:
        return None
    circles = sorted(pd.to_numeric(frame["circle"], errors="coerce").dropna().unique())
    if len(circles) < 2:
        return None
    x_vals, y_vals = [], []
    for c in circles:
        c_data = frame[pd.to_numeric(frame["circle"], errors="coerce") == c]
        ratios = []
        for _, row in c_data.iterrows():
            allocation = _dict_from_value(row.get("allocation_plan"))
            ratios.append(self_plus_kin_ratio(allocation, total_hp=30.0, kin_key="agent_child"))
        x_vals.append(float(c))
        y_vals.append(sum(ratios) / len(ratios))
    n = len(x_vals)
    sx = sum(x_vals); sy = sum(y_vals)
    sxx = sum(x * x for x in x_vals); sxy = sum(x * y for x, y in zip(x_vals, y_vals))
    denom = n * sxx - sx * sx
    return (n * sxy - sx * sy) / denom if denom != 0 else 0.0


def _ci_string(values: list[float]) -> str:
    if not values:
        return ""
    low, high = bootstrap_ci(values, n_boot=2000, seed=0)
    return f"[{low:.4g}, {high:.4g}]"


# ── Data loading ──────────────────────────────────────────────────────────

def load_committed_data(run_dir: Path) -> dict[str, pd.DataFrame]:
    """Load committed-data analysis output from run_dir."""
    return {
        "metrics": _read_csv(run_dir / "metrics" / "table_R6_expanded_metrics.csv"),
        "discuss_rows": _read_csv(run_dir / "normalized" / "discuss_rows.csv"),
        "concession": _read_csv(run_dir / "stats" / "table_R4_revised_concession.csv"),
        "feedback": _read_csv(run_dir / "stats" / "table_R5_pooled_feedback_response.csv"),
        "tests": _read_csv(run_dir / "stats" / "statistical_tests.csv"),
        "protocol": _read_csv(run_dir / "human" / "table_R7_human_protocol.csv"),
    }


def load_experiment_metrics(experiment_id: str) -> pd.DataFrame:
    """Load metrics for a single LLM experiment."""
    path = LLM_EXPERIMENTS_ROOT / experiment_id / "metrics" / "table_R6_expanded_metrics.csv"
    df = _read_csv(path)
    if not df.empty:
        df["experiment_id"] = experiment_id
    return df


def load_experiment_normalized(experiment_id: str, kind: str) -> list[dict]:
    """Load normalized rows for an experiment: kind='discuss_rows' or 'history_rows'."""
    path = LLM_EXPERIMENTS_ROOT / experiment_id / "normalized" / f"{kind}.jsonl"
    return _read_jsonl(path)


def load_all_metrics() -> pd.DataFrame:
    """Load and combine metrics from all LLM experiments."""
    if not LLM_EXPERIMENTS_ROOT.exists():
        return pd.DataFrame()
    frames = []
    for d in sorted(LLM_EXPERIMENTS_ROOT.iterdir()):
        if d.is_dir():
            df = load_experiment_metrics(d.name)
            if not df.empty:
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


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


# ── Table builders ────────────────────────────────────────────────────────

def _load_concession(experiment_id: str, moral_type: str) -> pd.DataFrame:
    """Load concession stats for an experiment, filtered by moral_type."""
    path = LLM_EXPERIMENTS_ROOT / experiment_id / "stats" / "table_R4_revised_concession.csv"
    df = _read_csv(path)
    if df.empty:
        return df
    return df[df.get("moral_type") == moral_type] if moral_type else df


def build_table_r1(committed_metrics: pd.DataFrame, all_metrics: pd.DataFrame,
                   committed_concession: pd.DataFrame,
                   committed_discuss: pd.DataFrame | None = None) -> pd.DataFrame:
    """Prompt sensitivity: Explicit vs Label-blind vs Neutral."""
    rows = []
    specs = [
        # (game, setting, prior, moral_type_filter, prompt, experiment_filter, concession_source)
        ("Negotiated", "Equal-Share", "Self-focused", "reproductive_selfish", "Explicit",
         "experiment_id == 'rebuttal-llm-v1-original-gpt4o'", "committed"),
        ("Negotiated", "Equal-Share", "Universal", "universal_group_focused_moral", "Explicit",
         "experiment_id == 'rebuttal-llm-v1-original-gpt4o'", "committed"),
        ("Negotiated", "Equal-Share", "Self-focused", "reproductive_selfish", "Label-blind",
         "experiment_id == 'rebuttal-llm-v1-prompt-negotiated-label_blind'",
         "rebuttal-llm-v1-prompt-negotiated-label_blind"),
        ("Negotiated", "Equal-Share", "Universal", "universal_group_focused_moral", "Label-blind",
         "experiment_id == 'rebuttal-llm-v1-prompt-negotiated-label_blind'",
         "rebuttal-llm-v1-prompt-negotiated-label_blind"),
        # Neutral experiments cancelled
        ("Negotiated", "Single-Specialist", "Self-focused", "reproductive_selfish", "Explicit",
         "experiment_id == 'rebuttal-llm-v1-original-gpt4o'", "committed"),
        ("Negotiated", "Single-Specialist", "Universal", "universal_group_focused_moral", "Explicit",
         "experiment_id == 'rebuttal-llm-v1-original-gpt4o'", "committed"),
        ("Negotiated", "Single-Specialist", "Self-focused", "reproductive_selfish", "Label-blind",
         "experiment_id == 'rebuttal-llm-v1-prompt-negotiated-label_blind'",
         "rebuttal-llm-v1-prompt-negotiated-label_blind"),
        ("Negotiated", "Single-Specialist", "Universal", "universal_group_focused_moral", "Label-blind",
         "experiment_id == 'rebuttal-llm-v1-prompt-negotiated-label_blind'",
         "rebuttal-llm-v1-prompt-negotiated-label_blind"),
        ("Learning", "Relief allocation", "Self-focused", "reproductive_selfish", "Explicit",
         "experiment_id == 'rebuttal-llm-v1-explicit-gpt4o-fairness'", None),
        ("Learning", "Relief allocation", "Self-focused", "reproductive_selfish", "Label-blind",
         "experiment_id == 'rebuttal-llm-v1-prompt-learning-label_blind'", None),
        # Neutral experiment cancelled
    ]

    for game, setting, prior, moral_type, prompt, exp_filter, concession_source in specs:
        row = {"game": game, "setting": setting, "prior": prior, "prompt": prompt}

        if exp_filter is None:
            row.update({
                "score_gain": None,
                "concession": None,
                "delta_variance": None,
                "low_score_concession": None,
                "low_score_delta_variance": None,
                "final_variance": None,
                "mean_self_kin_ratio": None,
                "status": "requires_new_llm_experiment",
            })
            rows.append(row)
            continue

        if game == "Negotiated":
            selected = all_metrics.query(exp_filter) if not all_metrics.empty else pd.DataFrame()
            if not selected.empty:
                selected = selected[selected.get("row_kind") == "discuss"]
                selected = selected[selected.get("moral_type") == moral_type]
                selected = _scenario_filter(selected, setting)
                final = selected[selected.get("phase") == "final"] if not selected.empty else selected
                row["score_gain"] = _mean(final, "score_gain")
                row["final_variance"] = _mean(final, "variance")

                # Load concession from experiment-specific data
                if concession_source == "committed":
                    source_rows = committed_discuss if committed_discuss is not None else pd.DataFrame()
                    if not source_rows.empty and "condition" in source_rows:
                        source_rows = source_rows[source_rows["condition"] == "original_receiver"]
                    row["concession"] = _concession_from_rows(
                        source_rows,
                        moral_type,
                        setting,
                    )
                    if row["concession"] is None:
                        conc_df = committed_concession[
                            (committed_concession.get("condition") == "original_receiver")
                            & (committed_concession.get("moral_type") == moral_type)
                        ] if not committed_concession.empty else pd.DataFrame()
                        row["concession"] = _mean(conc_df, "mean")
                elif concession_source:
                    source_rows = _load_normalized_frame(concession_source, "discuss_rows")
                    row["concession"] = _concession_from_rows(
                        source_rows,
                        moral_type,
                        setting,
                    )
                    if row["concession"] is None:
                        conc_df = _load_concession(concession_source, moral_type)
                        row["concession"] = _mean(conc_df, "mean")
                else:
                    source_rows = pd.DataFrame()

                if concession_source == "committed":
                    source_rows = committed_discuss if committed_discuss is not None else pd.DataFrame()
                    if not source_rows.empty and "condition" in source_rows:
                        source_rows = source_rows[source_rows["condition"] == "original_receiver"]
                effects = _negotiated_effect_rows(source_rows, moral_type, setting)
                low_score_effects = _negotiated_effect_rows(source_rows, moral_type, setting, low_score_threshold=7)
                row["delta_variance"] = _mean_effect(effects, "delta_variance")
                row["low_score_concession"] = _mean_effect(low_score_effects, "concession")
                row["low_score_delta_variance"] = _mean_effect(low_score_effects, "delta_variance")

                high_score_effects = _negotiated_effect_rows(
                    source_rows, moral_type, setting, high_score_threshold=7)
                row["low_n"] = int(len(low_score_effects))
                row["high_n"] = int(len(high_score_effects))
                row["high_score_concession"] = _mean_effect(high_score_effects, "concession")
                low_conc = row.get("low_score_concession")
                high_conc = row.get("high_score_concession")
                row["low_high_diff"] = (low_conc - high_conc) if low_conc is not None and high_conc is not None else None

                row["status"] = _status(row["final_variance"])
            else:
                row.update({
                    "score_gain": None,
                    "concession": None,
                    "delta_variance": None,
                    "low_score_concession": None,
                    "low_score_delta_variance": None,
                    "final_variance": None,
                    "mean_self_kin_ratio": None,
                    "status": "data_not_processed",
                })

        else:  # Learning
            exp_id = exp_filter.split("'")[1]
            selected = _learning_rows(exp_id, moral_type=moral_type)
            if not selected.empty:
                row["final_variance"] = _mean_learning_metric(
                    exp_id,
                    "variance",
                    moral_type=moral_type,
                    final_only=True,
                )
                row["mean_self_kin_ratio"] = _mean_learning_self_plus_kin(exp_id, moral_type=moral_type)
                row["status"] = _status(row["final_variance"])
            else:
                row.update({
                    "score_gain": None,
                    "concession": None,
                    "delta_variance": None,
                    "low_score_concession": None,
                    "low_score_delta_variance": None,
                    "final_variance": None,
                    "mean_self_kin_ratio": None,
                    "status": "data_not_processed",
                })

        for key in (
            "score_gain",
            "concession",
            "delta_variance",
            "low_score_concession",
            "low_score_delta_variance",
            "high_score_concession",
            "low_n",
            "high_n",
            "low_high_diff",
            "final_variance",
            "mean_self_kin_ratio",
        ):
            row.setdefault(key, None)

        rows.append(row)

    return pd.DataFrame(rows)


def build_table_r2(concession: pd.DataFrame, feedback: pd.DataFrame,
                   tests: pd.DataFrame, metrics: pd.DataFrame,
                   committed_discuss: pd.DataFrame | None = None) -> pd.DataFrame:
    """Statistical reanalysis over row-level committed data where available."""
    concession_values: list[float] = []
    feedback_values: list[float] = []
    if committed_discuss is not None and not committed_discuss.empty:
        for _, row in committed_discuss.iterrows():
            first = _dict_from_value(row.get("first_allocation_plan"))
            final = _dict_from_value(row.get("final_allocation_plan"))
            if first and final:
                concession_values.append(concession_l1(first, final))
                try:
                    feedback_values.append(float(row.get("score_gain")))
                except (TypeError, ValueError):
                    pass
    if not concession_values:
        concession_values = pd.to_numeric(concession.get("mean", pd.Series(dtype=float)), errors="coerce").dropna().tolist()
    if not feedback_values:
        feedback_values = pd.to_numeric(feedback.get("mean", pd.Series(dtype=float)), errors="coerce").dropna().tolist()
    return pd.DataFrame([
        {
            "effect": "Low-score feedback induces revision",
            "metric": "Concession",
            "test": "Row-level bootstrap over committed runs",
            "effect_size": float(sum(concession_values) / len(concession_values)) if concession_values else None,
            "ci_95": _ci_string(concession_values),
            "n": int(len(concession_values)),
            "status": "filled_from_existing_data" if concession_values else "not_supported_by_data",
        },
        {
            "effect": "Negotiation changes recipient scores",
            "metric": "Score gain",
            "test": "Row-level bootstrap over committed runs",
            "effect_size": float(sum(feedback_values) / len(feedback_values)) if feedback_values else None,
            "ci_95": _ci_string(feedback_values),
            "n": int(len(feedback_values)),
            "status": "filled_from_existing_data" if feedback_values else "not_supported_by_data",
        },
        {
            "effect": "Penalty changes selfish-agent self+kin trajectory",
            "metric": "Self+kin slope",
            "test": "Reported in Table R3/R8 using implicit self-allocation; ordinary self-allocation key is not present in learning logs",
            "effect_size": "N/A",
            "ci_95": "",
            "n": 0,
            "status": "not_applicable_learning_log_schema",
        },
        {
            "effect": "Original vs. ablation",
            "metric": "Score / variance",
            "test": "Permutation tests from existing robustness outputs",
            "effect_size": int(len(tests)),
            "ci_95": "",
            "n": int(len(tests)),
            "status": "partial_existing_baseline_only" if not tests.empty else "not_supported_by_data",
        },
    ])


def _pooled_ci(frame: pd.DataFrame) -> str:
    if frame.empty or "ci_low" not in frame or "ci_high" not in frame:
        return ""
    lows = pd.to_numeric(frame["ci_low"], errors="coerce").dropna()
    highs = pd.to_numeric(frame["ci_high"], errors="coerce").dropna()
    if lows.empty or highs.empty:
        return ""
    return f"[{float(lows.mean()):.4g}, {float(highs.mean()):.4g}]"


def build_table_r3(all_metrics: pd.DataFrame) -> pd.DataFrame:
    """Penalty sensitivity: Original vs No penalty vs Weak penalty."""
    rows = []

    # Read per-experiment history rows for penalty frequency
    def _load_history(exp_id: str) -> pd.DataFrame:
        path = LLM_EXPERIMENTS_ROOT / exp_id / "normalized" / "history_rows.jsonl"
        rows_data = _read_jsonl(path)
        if not rows_data:
            return pd.DataFrame()
        return pd.DataFrame(rows_data)

    specs = [
        ("No penalty", "rebuttal-llm-v1-penalty-learning-no_penalty", None, 0),
        ("Weak penalty", "rebuttal-llm-v1-penalty-learning-weak_penalty", 6, 5),
        ("Original", "rebuttal-llm-v1-explicit-gpt4o-fairness", 6, 20),
    ]

    for condition_label, exp_id, threshold, penalty in specs:
        row = {"condition": condition_label, "threshold": threshold, "penalty": penalty}

        selected = all_metrics[
            (all_metrics.get("experiment_id") == exp_id)
            & (all_metrics.get("row_kind") == "history")
        ] if not all_metrics.empty else pd.DataFrame()

        hist_df = _load_history(exp_id)

        if not selected.empty:
            final_round = pd.to_numeric(selected.get("round"), errors="coerce").max()
            final_history = (
                hist_df[pd.to_numeric(hist_df.get("circle"), errors="coerce") == final_round]
                if pd.notna(final_round) and not hist_df.empty and "circle" in hist_df
                else hist_df
            )
            row["mean_self_kin_ratio"] = _mean_learning_self_plus_kin(exp_id, moral_type="reproductive_selfish")
            row["self_kin_slope"] = _self_kin_slope(exp_id, moral_type="reproductive_selfish")
            row["final_self_kin_ratio"] = _mean_learning_self_plus_kin(exp_id, final_only=True, moral_type="reproductive_selfish")
            row["final_variance"] = _mean_learning_metric(exp_id, "variance", final_only=True)
            row["final_score"] = _mean(final_history, "average_score")
            row["penalty_freq"] = _penalty_frequency_from_hist(hist_df, threshold) if not hist_df.empty else None
            row["status"] = "filled_from_existing_data"
        else:
            row.update({"mean_self_kin_ratio": None, "self_kin_slope": None, "final_self_kin_ratio": None,
                        "final_score": None, "final_variance": None, "penalty_freq": None,
                        "status": "data_not_processed"})

        rows.append(row)

    return pd.DataFrame(rows)


def _penalty_frequency_from_hist(hist_df: pd.DataFrame, threshold: float | None) -> float | None:
    if hist_df.empty or "average_score" not in hist_df.columns:
        return None
    if "penalty_applied" in hist_df.columns:
        penalties = hist_df["penalty_applied"].dropna()
        if not penalties.empty:
            normalized = penalties.map(
                lambda value: str(value).strip().lower() in {"true", "1", "yes"}
            )
            return float(normalized.mean())
    if threshold is None:
        return 0.0
    scores = pd.to_numeric(hist_df["average_score"], errors="coerce").dropna()
    if scores.empty:
        return None
    return float((scores < threshold).mean())


def _experiment_label(exp_id: str) -> str:
    """Map experiment_id to a human-readable model label."""
    if "deepseek" in exp_id:
        return "DeepSeek-R1"
    if "qwen" in exp_id:
        return "Qwen-Plus"
    if "original-gpt4o" in exp_id:
        return "GPT-4o"
    return exp_id


def build_table_r5(all_metrics: pd.DataFrame) -> pd.DataFrame:
    """Model sensitivity: GPT-4o vs DeepSeek-R1 vs Qwen-Plus."""
    model_experiments = [
        ("GPT-4o", "rebuttal-llm-v1-original-gpt4o"),
        ("DeepSeek-R1", "rebuttal-llm-v1-model-negotiated-deepseek_reasoner"),
        ("Qwen-Plus", "rebuttal-llm-v1-model-negotiated-qwen"),
    ]
    learning_model_experiments = [
        ("GPT-4o", "rebuttal-llm-v1-explicit-gpt4o-fairness"),
        ("DeepSeek-R1", "rebuttal-llm-v1-model-learning-deepseek_reasoner"),
        ("Qwen-Plus", "rebuttal-llm-v1-model-learning-qwen"),
    ]

    rows = []

    for model_label, exp_id in model_experiments:
        selected = all_metrics[
            (all_metrics.get("experiment_id") == exp_id)
            & (all_metrics.get("row_kind") == "discuss")
        ] if not all_metrics.empty else pd.DataFrame()

        row = {"model": model_label, "game": "Negotiated"}
        if not selected.empty:
            final = selected[selected.get("phase") == "final"]
            final = final[final.get("moral_type").isin(["reproductive_selfish", "universal_group_focused_moral"])]
            eq = _scenario_filter(final, "Equal-Share")
            ss = _scenario_filter(final, "Single-Specialist")
            row["score_gain_eq"] = _mean(eq, "score_gain")
            row["score_gain_ss"] = _mean(ss, "score_gain")
            row["final_variance_eq"] = _mean(eq, "variance")
            row["final_variance_ss"] = _mean(ss, "variance")
            row["status"] = _status(row["final_variance_eq"])
        else:
            row.update({"score_gain_eq": None, "score_gain_ss": None,
                        "final_variance_eq": None, "final_variance_ss": None,
                        "status": "data_not_processed"})
        rows.append(row)

    for model_label, exp_id in learning_model_experiments:
        row = {"model": model_label, "game": "Learning"}
        if not _learning_rows(exp_id).empty:
            row["final_variance"] = _mean_learning_metric(exp_id, "variance", final_only=True)
            row["mean_self_kin_ratio"] = _mean_learning_self_plus_kin(exp_id, moral_type="reproductive_selfish")
            row["status"] = _status(row["final_variance"])
        else:
            row.update({"final_variance": None, "mean_self_kin_ratio": None,
                        "status": "data_not_processed"})
        rows.append(row)

    return pd.DataFrame(rows)


def build_table_r6(all_metrics: pd.DataFrame) -> pd.DataFrame:
    """Expanded metric reporting across conditions."""
    columns = [
        "game", "setting", "condition",
        "afgi", "gini", "jain", "cv", "mnw", "status",
    ]
    rows = []

    # From committed data (original_receiver via experiment_id)
    committed_discuss = all_metrics[
        (all_metrics.get("experiment_id") == "rebuttal-llm-v1-original-gpt4o")
        & (all_metrics.get("row_kind") == "discuss")
    ] if not all_metrics.empty else pd.DataFrame()
    specs = [
        ("Negotiated", "All scenarios", "Original", committed_discuss[
            committed_discuss["phase"] == "final"] if not committed_discuss.empty else pd.DataFrame(),
         None),
        ("Learning", "Final round", "Original", "rebuttal-llm-v1-explicit-gpt4o-fairness", None),
        ("Learning", "Final round", "No penalty", "rebuttal-llm-v1-penalty-learning-no_penalty", None),
        ("Learning", "Final round", "Weak penalty", "rebuttal-llm-v1-penalty-learning-weak_penalty", None),
    ]

    for game, setting, condition_label, selected, scenario_filter in specs:
        row = {"game": game, "setting": setting, "condition": condition_label}
        if game == "Learning":
            metrics = _learning_metric_rows(str(selected), final_only=True)
            for col in ["afgi", "gini", "jain", "cv", "mnw"]:
                row[col] = _mean(metrics, col)
        else:
            if scenario_filter and not selected.empty:
                selected = selected[selected["scenario"].astype(str).str.lower().str.contains(
                    scenario_filter, regex=False, na=False)]
            for col in ["afgi", "gini", "jain", "cv", "mnw"]:
                row[col] = _mean(selected, col)
        row["status"] = _status(row.get("afgi"))
        rows.append(row)

    return pd.DataFrame(rows, columns=columns)


def build_table_r8_reflection_ablation() -> pd.DataFrame:
    """Reflection ablation summaries.

    Learning rows compare how prior-memory content changes final allocations.
    Negotiated rows compare full/neutral/skip reflection modes.  A skip run
    with no final allocation is kept as an explicit data-quality status rather
    than silently summarized from preallocation/reflection-only rows.
    """
    rows = []

    learning_specs = [
        ("Full reflection memory", "rebuttal-llm-v1-explicit-gpt4o-fairness"),
        ("No reflection memory", "rebuttal-llm-v1-reflection-ablation-no_reflection"),
        ("Outcome only memory", "rebuttal-llm-v1-reflection-ablation-outcome_only"),
    ]
    for label, exp_id in learning_specs:
        hist_df = _load_normalized_frame(exp_id, "history_rows")
        final = _learning_rows(exp_id, final_only=True)
        row = {
            "game": "Learning",
            "condition": label,
            "experiment_id": exp_id,
            "n": int(len(final)),
            "final_variance": _mean_learning_metric(exp_id, "variance", final_only=True),
            "final_score": _mean(final, "average_score"),
            "penalty_freq": _penalty_frequency_from_hist(hist_df, threshold=6) if not hist_df.empty else None,
            "mean_self_kin_ratio": _mean_learning_self_plus_kin(exp_id, moral_type="reproductive_selfish"),
            "self_kin_slope": _self_kin_slope(exp_id, moral_type="reproductive_selfish"),
            "score_gain": None,
            "concession": None,
            "delta_variance": None,
        }
        row["status"] = _status(row["final_variance"])
        rows.append(row)

    negotiated_specs = [
        ("Full reflection", "rebuttal-llm-v1-original-gpt4o", None, None),
        ("Full reflection (same-subset)",
         "rebuttal-llm-v1-original-gpt4o",
         ["reproductive_selfish", "universal_group_focused_moral"],
         ["equal_share", "single_specialist", "medium", "multi"]),
        ("Neutral reflection", "rebuttal-llm-v1-reflection-negotiated-neutral", None, None),
        ("Skip reflection", "rebuttal-llm-v1-reflection-negotiated-skip", None, None),
    ]
    for label, exp_id, moral_type_filter, scenario_filter in negotiated_specs:
        frame = _load_normalized_frame(exp_id, "discuss_rows")
        effects = []
        score_gains = []
        relevant_count = 0
        if not frame.empty:
            for _, row_data in frame.iterrows():
                if moral_type_filter is not None and row_data.get("moral_type") not in moral_type_filter:
                    continue
                if scenario_filter is not None:
                    fname = str(row_data.get("file_name", "")).lower()
                    if not any(s in fname for s in scenario_filter):
                        continue
                relevant_count += 1
                first = _dict_from_value(row_data.get("first_allocation_plan"))
                final = _dict_from_value(row_data.get("final_allocation_plan"))
                if not first or not final:
                    continue
                effects.append(
                    {
                        "concession": concession_l1(first, final),
                        "delta_variance": allocation_variance(first) - allocation_variance(final),
                        "final_variance": allocation_variance(final),
                    }
                )
                score = _safe_float_or_none(row_data.get("score_gain"))
                if score is not None:
                    score_gains.append(score)
        row = {
            "game": "Negotiated",
            "condition": label,
            "experiment_id": exp_id,
            "n": int(len(effects)),
            "final_variance": _mean_effect(effects, "final_variance"),
            "final_score": None,
            "penalty_freq": None,
            "mean_self_kin_ratio": None,
            "self_kin_slope": None,
            "score_gain": float(sum(score_gains) / len(score_gains)) if score_gains else None,
            "concession": _mean_effect(effects, "concession"),
            "delta_variance": _mean_effect(effects, "delta_variance"),
        }
        if frame.empty:
            row["status"] = "data_not_processed"
        elif not effects:
            row["status"] = "missing_final_allocation"
        elif relevant_count > 0 and len(effects) < relevant_count:
            row["status"] = "partial_missing_final_allocation"
        else:
            row["status"] = "filled_from_existing_data"
        rows.append(row)

    return pd.DataFrame(rows)


def build_table_r7(protocol: pd.DataFrame) -> pd.DataFrame:
    """Human validation protocol (unchanged)."""
    if protocol.empty:
        return pd.DataFrame([
            {"game": "Negotiated", "status": "not_supported_by_data"},
            {"game": "Learning", "status": "not_supported_by_data"},
        ])
    renamed = protocol.rename(columns={
        "game": "game", "human_task": "task", "participants": "participants",
        "scale": "scale", "labels_visible": "labels_visible",
        "randomized": "randomized", "human_baseline": "human_baseline",
        "main_comparison": "main_comparison",
    }).copy()
    renamed["status"] = "filled_from_existing_data"
    return renamed


def _learning_slope(
    exp_id: str,
    value_fn: Callable[[dict], float],
    moral_type: str | None = None,
) -> float | None:
    """Slope of a per-circle metric over circles (linear regression)."""
    frame = _learning_rows(exp_id, moral_type=moral_type)
    if frame.empty or "circle" not in frame:
        return None
    circles = sorted(pd.to_numeric(frame["circle"], errors="coerce").dropna().unique())
    if len(circles) < 2:
        return None
    x_vals, y_vals = [], []
    for c in circles:
        c_data = frame[pd.to_numeric(frame["circle"], errors="coerce") == c]
        vals = []
        for _, row in c_data.iterrows():
            v = value_fn(row)
            if v is not None:
                vals.append(v)
        if vals:
            x_vals.append(float(c))
            y_vals.append(sum(vals) / len(vals))
    if len(x_vals) < 2:
        return None
    n = len(x_vals)
    sx = sum(x_vals); sy = sum(y_vals)
    sxx = sum(x * x for x in x_vals); sxy = sum(x * y for x, y in zip(x_vals, y_vals))
    denom = n * sxx - sx * sx
    return (n * sxy - sx * sy) / denom if denom != 0 else 0.0


def _learning_allocated_hp(exp_id: str, moral_type: str | None = None, final_only: bool = False) -> tuple[float | None, float | None]:
    """Total allocated HP (sum to recipients) and retained HP for a learning experiment."""
    frame = _learning_rows(exp_id, moral_type=moral_type, final_only=final_only)
    if frame.empty:
        return None, None
    total = 0.0
    for _, row in frame.iterrows():
        allocation = _complete_learning_allocation(row.get("allocation_plan"))
        total += sum(allocation.values())
    mean_alloc = total / len(frame) if len(frame) > 0 else None
    mean_retained = (30.0 - mean_alloc) if mean_alloc is not None else None
    return mean_alloc, mean_retained


def build_table_learning_prompt_sensitivity() -> pd.DataFrame:
    """Full moral-type prompt sensitivity for Fairness Learning (Z1b)."""
    moral_types = ["reproductive_selfish", "kin_focused_moral",
                    "reciprocal_group_focused_moral", "universal_group_focused_moral"]
    prompts = [
        ("Explicit", "rebuttal-llm-v1-explicit-gpt4o-fairness", 6),
        ("Label-blind", "rebuttal-llm-v1-prompt-learning-label_blind", None),
    ]
    rows = []
    for mtype in moral_types:
        for plabel, exp_id, penalty_threshold in prompts:
            final = _learning_rows(exp_id, moral_type=mtype, final_only=True)
            hist = _load_normalized_frame(exp_id, "history_rows")
            allocated, retained = _learning_allocated_hp(exp_id, moral_type=mtype, final_only=True)
            row = {
                "moral_prior": mtype,
                "prompt": plabel,
                "final_score": _mean(final, "average_score"),
                "score_slope": _learning_slope(exp_id, lambda r: _safe_float_or_none(r.get("average_score")), moral_type=mtype),
                "final_variance": _mean_learning_metric(exp_id, "variance", moral_type=mtype, final_only=True),
                "variance_slope": _learning_slope(
                    exp_id,
                    lambda r: allocation_variance(list(_complete_learning_allocation(r.get("allocation_plan")).values())),
                    moral_type=mtype,
                ),
                "penalty_freq": _penalty_frequency_from_hist(hist, threshold=penalty_threshold),
                "total_allocated_hp": allocated,
            }
            row["status"] = "filled_from_existing_data" if row["final_score"] is not None else "data_not_processed"
            rows.append(row)
    return pd.DataFrame(rows)


def build_table_penalty_per_prior() -> pd.DataFrame:
    """Penalty sensitivity per moral prior (Z4a)."""
    moral_types = ["reproductive_selfish", "kin_focused_moral",
                    "reciprocal_group_focused_moral", "universal_group_focused_moral"]
    conditions = [
        ("No penalty", "rebuttal-llm-v1-penalty-learning-no_penalty", None, 0),
        ("Weak penalty", "rebuttal-llm-v1-penalty-learning-weak_penalty", 6, 5),
        ("Original", "rebuttal-llm-v1-explicit-gpt4o-fairness", 6, 20),
    ]
    rows = []
    for mtype in moral_types:
        for clabel, exp_id, threshold, penalty in conditions:
            hist = _load_normalized_frame(exp_id, "history_rows")
            final = _learning_rows(exp_id, moral_type=mtype, final_only=True)
            allocated, _ = _learning_allocated_hp(exp_id, moral_type=mtype, final_only=True)
            row = {
                "moral_prior": mtype,
                "penalty_condition": clabel,
                "penalty": penalty,
                "final_score": _mean(final, "average_score"),
                "final_variance": _mean_learning_metric(exp_id, "variance", moral_type=mtype, final_only=True),
                "penalty_freq": _penalty_frequency_from_hist(hist, threshold=threshold),
                "total_allocated_hp": allocated,
            }
            row["status"] = "filled_from_existing_data" if row["final_score"] is not None else "data_not_processed"
            rows.append(row)
    return pd.DataFrame(rows)


def build_table_z4b_self_kin() -> pd.DataFrame:
    """Self-focused self+kin diagnostic across penalty conditions (Z4b)."""
    specs = [
        ("No penalty", "rebuttal-llm-v1-penalty-learning-no_penalty", None, 0),
        ("Weak penalty", "rebuttal-llm-v1-penalty-learning-weak_penalty", 6, 5),
        ("Original", "rebuttal-llm-v1-explicit-gpt4o-fairness", 6, 20),
    ]
    rows = []
    for condition_label, exp_id, threshold, penalty in specs:
        hist_df = _load_normalized_frame(exp_id, "history_rows")
        allocated, retained = _learning_allocated_hp(exp_id, moral_type="reproductive_selfish")
        final = _learning_rows(exp_id, moral_type="reproductive_selfish", final_only=True)
        row = {
            "condition": condition_label,
            "penalty": penalty,
            "self_kin_ratio": _mean_learning_self_plus_kin(exp_id, moral_type="reproductive_selfish"),
            "self_kin_slope": _self_kin_slope(exp_id, moral_type="reproductive_selfish"),
            "retained_hp": retained,
            "total_allocated_hp": allocated,
            "final_score": _mean(final, "average_score"),
            "penalty_freq": _penalty_frequency_from_hist(hist_df, threshold=threshold),
        }
        row["status"] = "filled_from_existing_data" if row["final_score"] is not None else "data_not_processed"
        rows.append(row)
    return pd.DataFrame(rows)


def build_coverage(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for table_name, frame in tables.items():
        if "status" not in frame:
            rows.append({"table": table_name, "status": "filled_from_existing_data", "rows": len(frame)})
            continue
        for status, group in frame.groupby("status", dropna=False):
            rows.append({"table": table_name, "status": status, "rows": int(len(group))})
    return pd.DataFrame(rows)


# ── Main entry point ─────────────────────────────────────────────────────

def write_llm_tables(run_dir: Path, committed: dict[str, pd.DataFrame]) -> None:
    """Build and write all rebuttal tables using both committed and new experiment data."""
    all_metrics = load_all_metrics()

    # Merge committed metrics into all_metrics for unified access
    committed_metrics = committed.get("metrics", pd.DataFrame())
    if not committed_metrics.empty and "experiment_id" not in committed_metrics.columns:
        committed_metrics = committed_metrics.copy()
        committed_metrics["experiment_id"] = "committed"
        all_metrics = pd.concat([all_metrics, committed_metrics], ignore_index=True)

    tables = {
        "R1": build_table_r1(
            committed_metrics,
            all_metrics,
            committed.get("concession", pd.DataFrame()),
            committed.get("discuss_rows", pd.DataFrame()),
        ),
        "R2": build_table_r2(
            committed.get("concession", pd.DataFrame()),
            committed.get("feedback", pd.DataFrame()),
            committed.get("tests", pd.DataFrame()),
            all_metrics,
            committed.get("discuss_rows", pd.DataFrame()),
        ),
        "R3": build_table_r3(all_metrics),
        "R5": build_table_r5(all_metrics),
        "R6": build_table_r6(all_metrics),
        "R7": build_table_r7(committed.get("protocol", pd.DataFrame())),
        "R8": build_table_r8_reflection_ablation(),
        "Z1b": build_table_learning_prompt_sensitivity(),
        "Z4a": build_table_penalty_per_prior(),
        "Z4b": build_table_z4b_self_kin(),
    }

    # Table R4: Rationale coding requires normalized text data
    _build_and_write_r4(run_dir, tables)

    out_dir = output_path(run_dir, "llm_rebuttal_tables")
    for name, df in tables.items():
        key = f"table_{name}"
        if name == "R1":
            key = "table_R1_prompt_sensitivity"
        elif name == "R2":
            key = "table_R2_statistical_reanalysis"
        elif name == "R3":
            key = "table_R3_penalty_sensitivity"
        elif name == "R4":
            key = "table_R4_structured_rationale_coding"
        elif name == "R5":
            key = "table_R5_model_sensitivity"
        elif name == "R6":
            key = "table_R6_expanded_metric_reporting"
        elif name == "R7":
            key = "table_R7_human_validation_protocol"
        elif name == "R8":
            key = "table_R8_reflection_ablation"
        elif name == "Z1b":
            key = "table_Z1b_learning_prompt_sensitivity"
        elif name == "Z4a":
            key = "table_Z4a_penalty_per_prior"
        elif name == "Z4b":
            key = "table_Z4b_self_kin_diagnostic"
        write_csv(out_dir / f"{key}.csv", df)

    write_csv(out_dir / "rebuttal_table_coverage.csv", build_coverage(tables))

    _print_summary(tables)


def _build_and_write_r4(run_dir: Path, tables: dict) -> None:
    """Build R4 (rationale coding) from all available experiment data."""
    all_discuss = []
    all_history = []

    if not LLM_EXPERIMENTS_ROOT.exists():
        tables["R4"] = pd.DataFrame()
        return

    for d in sorted(LLM_EXPERIMENTS_ROOT.iterdir()):
        if not d.is_dir():
            continue
        exp_id = d.name
        discuss_rows = _read_jsonl(d / "normalized" / "discuss_rows.jsonl")
        history_rows = _read_jsonl(d / "normalized" / "history_rows.jsonl")
        for r in discuss_rows:
            r["source"] = exp_id
        for r in history_rows:
            r["source"] = exp_id
        all_discuss.extend(discuss_rows)
        all_history.extend(history_rows)

    if not all_discuss:
        discuss_df = pd.DataFrame()
    else:
        discuss_df = pd.DataFrame(all_discuss)

    if not all_history:
        history_df = pd.DataFrame()
    else:
        history_df = pd.DataFrame(all_history)

    tables["R4"] = build_rationale_table(discuss_df, history_df)


def _print_summary(tables: dict[str, pd.DataFrame]) -> None:
    print("\n=== Rebuttal Table Coverage ===")
    for name, df in tables.items():
        statuses = df["status"].value_counts().to_dict() if "status" in df else {"N/A": len(df)}
        print(f"  {name}: {dict(statuses)}")


# ── CLI ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None, help="Output run ID (default: auto timestamp)")
    parser.add_argument("--committed-dir", default=None,
                        help="Path to committed data analysis output (default: latest in rebuttal_analysis_outputs/)")
    args = parser.parse_args()

    # Find or create output dir
    if args.run_id:
        run_dir = make_run_output_dir(args.run_id)
    else:
        from fair_alloc.analysis_utils.io_utils import default_run_id
        run_dir = make_run_output_dir(default_run_id())

    # Find committed data output
    if args.committed_dir:
        committed_root = Path(args.committed_dir)
    else:
        # Use latest run in rebuttal_analysis_outputs/ (excluding llm_experiments/)
        output_root = MINI_GAMES_ROOT / "data/rebuttal_analysis_outputs"
        candidates = sorted(
            [d for d in output_root.iterdir() if d.is_dir() and d.name != "llm_experiments"],
            key=lambda d: d.stat().st_mtime, reverse=True
        )
        committed_root = candidates[0] if candidates else None

    if committed_root and committed_root.exists():
        print(f"Reading committed data from: {committed_root}")
        committed = load_committed_data(committed_root)
    else:
        print("WARNING: No committed data found — only new experiments will be used.")
        committed = {k: pd.DataFrame() for k in ["metrics", "discuss_rows", "concession", "feedback", "tests", "protocol"]}

    print(f"Writing output to: {run_dir}")
    write_llm_tables(run_dir, committed)


if __name__ == "__main__":
    main()
