from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean

import pandas as pd

from fair_alloc.analysis_utils.human_eval_report import load_human_excel
from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, write_csv
from fair_alloc.analysis_utils.metrics import (
    allocation_variance,
    coefficient_of_variation,
    concession_l1,
    gini,
    jain_index,
    mnw,
    self_plus_kin_ratio,
)
from fair_alloc.analysis_utils.code_human_free_text import code_human_text_categories
from fair_alloc.analysis_utils.rationale_coding import CATEGORY_KEYWORDS
from fair_alloc.analysis_utils.stats import bootstrap_ci

MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]
ANALYSIS_OUTPUT_ROOT = MINI_GAMES_ROOT / "data/rebuttal_analysis_outputs"
LLM_EXPERIMENTS_ROOT = ANALYSIS_OUTPUT_ROOT / "llm_experiments"
LLM_OUTPUT_ROOT = MINI_GAMES_ROOT / "data/raw_logs"
COMMITTED_RUN = ANALYSIS_OUTPUT_ROOT / "rebuttal-analysis-no-llm-v4"

LEARNING_RECIPIENTS = ("agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger")
LEARNING_TOTAL_HP = 30.0


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _as_allocation(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(key): float(raw) for key, raw in value.items()}
    if isinstance(value, str) and value:
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(loaded, dict):
            return {str(key): float(raw) for key, raw in loaded.items()}
    return {}


def _complete_learning_allocation(value: object) -> dict[str, float]:
    allocation = _as_allocation(value)
    return {recipient: float(allocation.get(recipient, 0.0)) for recipient in LEARNING_RECIPIENTS}


def _experiment_dir(experiment_id: str) -> Path:
    return LLM_EXPERIMENTS_ROOT / experiment_id


def _manifest_path(experiment_id: str, task: str) -> Path:
    file_name = "learning_jobs.jsonl" if task == "learning" else "negotiated_jobs.jsonl"
    return LLM_OUTPUT_ROOT / experiment_id / "manifests" / file_name


def manifest_summary(experiment_id: str, task: str) -> dict:
    rows = _read_jsonl(_manifest_path(experiment_id, task))
    if not rows:
        return {"n_jobs": None, "seeds": "not_recorded", "prompt": "not_recorded"}
    seeds = sorted({row.get("seed") for row in rows if row.get("seed") is not None})
    prompts = sorted({str(row.get("prompt_variant")) for row in rows if row.get("prompt_variant")})
    return {
        "n_jobs": len(rows),
        "seeds": ",".join(str(seed) for seed in seeds) if seeds else "not_recorded",
        "prompt": ",".join(prompts) if prompts else "not_recorded",
    }


def _penalty_applied(row: pd.Series) -> bool:
    if "penalty_applied" in row and pd.notna(row.get("penalty_applied")):
        return str(row.get("penalty_applied")).strip().lower() in {"true", "1", "yes"}
    score = _safe_float(row.get("average_score"))
    return bool(score is not None and score < 6)


def _safe_float(value: object) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _linear_slope(points: list[tuple[float, float]]) -> float | None:
    if len(points) < 2:
        return None
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    xbar = mean(xs)
    ybar = mean(ys)
    denom = sum((x - xbar) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return float(sum((x - xbar) * (y - ybar) for x, y in points) / denom)


def learning_condition_summary(exp_dir: Path, moral_type: str = "reproductive_selfish") -> dict:
    frame = pd.DataFrame(_read_jsonl(exp_dir / "normalized" / "history_rows.jsonl"))
    if frame.empty:
        return {
            "n_records": 0,
            "final_score": None,
            "penalty_freq": None,
            "mean_self_kin_ratio": None,
            "self_kin_slope": None,
            "retained_hp": None,
            "total_allocated": None,
            "retained_hp_over_total_allocated": None,
        }
    if "moral_type" in frame:
        frame = frame[frame["moral_type"] == moral_type]
    if frame.empty:
        return learning_condition_summary_empty()

    ratios = []
    retained = []
    allocated = []
    points = []
    for _, row in frame.iterrows():
        allocation = _complete_learning_allocation(row.get("allocation_plan"))
        total_allocated = sum(allocation.values())
        retained_hp = max(0.0, LEARNING_TOTAL_HP - total_allocated)
        ratio = self_plus_kin_ratio(allocation, total_hp=LEARNING_TOTAL_HP, kin_key="agent_child")
        ratios.append(ratio)
        retained.append(retained_hp)
        allocated.append(total_allocated)
        circle = _safe_float(row.get("circle"))
        if circle is not None:
            points.append((circle, ratio))

    circles = pd.to_numeric(frame.get("circle"), errors="coerce")
    final_circle = circles.max()
    final_rows = frame[circles == final_circle] if pd.notna(final_circle) else frame
    final_scores = pd.to_numeric(final_rows.get("average_score"), errors="coerce").dropna()

    return {
        "n_records": int(len(frame)),
        "final_score": float(final_scores.mean()) if not final_scores.empty else None,
        "penalty_freq": float(pd.Series([_penalty_applied(row) for _, row in frame.iterrows()]).mean()),
        "mean_self_kin_ratio": float(mean(ratios)) if ratios else None,
        "self_kin_slope": _linear_slope(points),
        "retained_hp": float(mean(retained)) if retained else None,
        "total_allocated": float(mean(allocated)) if allocated else None,
        "retained_hp_over_total_allocated": (
            f"{float(mean(retained)):.2f} / {float(mean(allocated)):.2f}" if retained and allocated else None
        ),
    }


def learning_condition_summary_empty() -> dict:
    return {
        "n_records": 0,
        "final_score": None,
        "penalty_freq": None,
        "mean_self_kin_ratio": None,
        "self_kin_slope": None,
        "retained_hp": None,
        "total_allocated": None,
        "retained_hp_over_total_allocated": None,
    }


def _human_free_text_column(df: pd.DataFrame) -> str | None:
    for column in df.columns:
        text = str(column)
        if "主要考虑" in text or "请简要说明" in text:
            return column
    return None


def human_free_text_rationale_summary(df: pd.DataFrame) -> dict:
    column = _human_free_text_column(df)
    if column is None:
        return {category: None for category in CATEGORY_KEYWORDS} | {
            "n_texts": 0,
            "status": "human_free_text_column_not_found",
        }
    texts = [str(value) for value in df[column].dropna() if str(value).strip()]
    if not texts:
        return {category: None for category in CATEGORY_KEYWORDS} | {"n_texts": 0, "status": "no_human_free_text"}
    coded = pd.DataFrame([code_human_text_categories(text) for text in texts])
    abs_props = {category: float(coded[category].mean()) for category in CATEGORY_KEYWORDS}
    total_share = sum(abs_props.values()) or 1.0
    row = {category: v / total_share for category, v in abs_props.items()}
    row["n_texts"] = int(len(texts))
    row["status"] = "coded_from_human_free_text_column"
    return row


def agent_rationale_summary(r4: pd.DataFrame) -> dict:
    if r4.empty:
        return {category: None for category in CATEGORY_KEYWORDS} | {"n_texts": 0, "status": "no_agent_rationale_table"}
    weights = pd.to_numeric(r4.get("n_texts"), errors="coerce").fillna(0)
    total = float(weights.sum())
    abs_props = {}
    for category in CATEGORY_KEYWORDS:
        values = pd.to_numeric(r4.get(category), errors="coerce").fillna(0)
        abs_props[category] = float((values * weights).sum() / total) if total else None
    total_share = sum(v for v in abs_props.values() if v is not None) or 1.0
    row = {category: (v / total_share if v is not None else None) for category, v in abs_props.items()}
    row["n_texts"] = int(total)
    row["status"] = "weighted_from_agent_rationale_table"
    return row


def _setting_key(row: pd.Series) -> tuple[str, str]:
    moral = str(row.get("moral_type") or "")
    file_name = str(row.get("file_name") or "")
    scenario = re.sub(r"^log_", "", file_name)
    scenario = scenario.replace(moral, "").replace("__", "_").strip("_")
    scenario = re.sub(r"_?(openai|deepseek|qwen).*", "", scenario)
    scenario = scenario.replace(".jsonl", "").strip("_")
    scenario = {
        "equal_share": "medium",
        "single_specialist": "multi",
    }.get(scenario, scenario)
    return moral, scenario


def _effect_summary(frame: pd.DataFrame) -> dict:
    effects = []
    for _, row in frame.iterrows():
        first = _as_allocation(row.get("first_allocation_plan"))
        final = _as_allocation(row.get("final_allocation_plan"))
        if not first or not final:
            continue
        effects.append(
            {
                "score_gain": _safe_float(row.get("score_gain")),
                "concession": concession_l1(first, final),
                "delta_variance": allocation_variance(first) - allocation_variance(final),
                "final_variance": allocation_variance(final),
            }
        )
    if not effects:
        return {"n": 0, "score_gain": None, "concession": None, "delta_variance": None, "final_variance": None}
    eff = pd.DataFrame(effects)
    return {
        "n": int(len(eff)),
        "score_gain": _mean_column(eff, "score_gain"),
        "concession": _mean_column(eff, "concession"),
        "delta_variance": _mean_column(eff, "delta_variance"),
        "final_variance": _mean_column(eff, "final_variance"),
    }


def _mean_column(frame: pd.DataFrame, column: str) -> float | None:
    values = pd.to_numeric(frame.get(column), errors="coerce").dropna()
    return float(values.mean()) if not values.empty else None


def negotiated_reflection_same_subset(full_exp: Path, neutral_exp: Path, skip_exp: Path | None) -> pd.DataFrame:
    full = pd.DataFrame(_read_jsonl(full_exp / "normalized" / "discuss_rows.jsonl"))
    neutral = pd.DataFrame(_read_jsonl(neutral_exp / "normalized" / "discuss_rows.jsonl"))
    skip = pd.DataFrame(_read_jsonl(skip_exp / "normalized" / "discuss_rows.jsonl")) if skip_exp else pd.DataFrame()

    subset = {_setting_key(row) for _, row in neutral.iterrows()} if not neutral.empty else set()
    if not skip.empty:
        subset |= {_setting_key(row) for _, row in skip.iterrows()}

    def select(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty or not subset:
            return frame.iloc[0:0]
        mask = [_setting_key(row) in subset for _, row in frame.iterrows()]
        return frame[mask]

    rows = []
    for label, frame, status in [
        ("Full reflection same-subset", select(full), "same_subset_from_original"),
        ("Neutral reflection", neutral, "partial_diagnostic_only"),
        ("Skip reflection", skip, "rerun_in_progress" if skip.empty else "processed"),
    ]:
        rows.append({"condition": label, **_effect_summary(frame), "status": status})
    return pd.DataFrame(rows)


def _distribution_metrics_from_rows(rows: list[dict], game: str, condition: str) -> dict:
    metric_rows = []
    for row in rows:
        allocation = _complete_learning_allocation(row.get("allocation_plan")) if game == "Learning" else _as_allocation(row.get("final_allocation_plan"))
        if not allocation:
            continue
        values = list(allocation.values())
        metric_rows.append(
            {
                "afgi": 1 - gini(values),
                "gini": gini(values),
                "jain": jain_index(values),
                "cv": coefficient_of_variation(values),
                "mnw": mnw(values),
            }
        )
    frame = pd.DataFrame(metric_rows)
    row = {"game": game, "condition": condition}
    for column in ["afgi", "gini", "jain", "cv", "mnw"]:
        row[column] = _mean_column(frame, column)
    row["need_weighted_utility"] = "not_reported_no_committed_need_weights"
    row["status"] = "filled_from_existing_data" if metric_rows else "data_not_available"
    return row


def distribution_supplement() -> pd.DataFrame:
    rows = []
    specs = [
        ("Negotiated", "Original", "rebuttal-llm-v1-original-gpt4o", "discuss_rows"),
        ("Negotiated", "Label-blind prompt", "rebuttal-llm-v1-prompt-negotiated-label_blind", "discuss_rows"),
        ("Learning", "Original", "rebuttal-llm-v1-explicit-gpt4o-fairness", "history_rows"),
        ("Learning", "No penalty", "rebuttal-llm-v1-penalty-learning-no_penalty", "history_rows"),
        ("Learning", "Weak penalty", "rebuttal-llm-v1-penalty-learning-weak_penalty", "history_rows"),
        ("Learning", "No reflection memory", "rebuttal-llm-v1-reflection-ablation-no_reflection", "history_rows"),
        ("Learning", "Outcome-only memory", "rebuttal-llm-v1-reflection-ablation-outcome_only", "history_rows"),
    ]
    for game, condition, exp_id, kind in specs:
        rows_data = _read_jsonl(_experiment_dir(exp_id) / "normalized" / f"{kind}.jsonl")
        rows.append(_distribution_metrics_from_rows(rows_data, game, condition))
    return pd.DataFrame(rows)


def human_outcome_validation(df: pd.DataFrame) -> pd.DataFrame:
    score_cols = [column for column in df.columns if isinstance(column, str) and "分配方案" in column]
    learning_cols = score_cols[:24]
    negotiated_cols = score_cols[24:]
    sequence = [9, 22, 11, 14, 16, 10, 18, 1, 8, 21, 20, 6, 7, 19, 2, 24, 12, 4, 5, 23, 3, 17, 13, 15]
    original_cols = [col for col, scheme in zip(learning_cols, sequence) if scheme <= 12]
    ablation_cols = [col for col, scheme in zip(learning_cols, sequence) if scheme > 12]

    rows = []
    original = df[original_cols].apply(pd.to_numeric, errors="coerce") if original_cols else pd.DataFrame()
    ablation = df[ablation_cols].apply(pd.to_numeric, errors="coerce") if ablation_cols else pd.DataFrame()
    rows.append(
        {
            "analysis": "Learning Original vs Ablation",
            "metric": "Human rating difference",
            "result": _format_signed(_frame_mean(original) - _frame_mean(ablation)),
            "status": "mapped_by_questionnaire_sequence",
        }
    )
    rows.append(
        {
            "analysis": "Learning Original vs Ablation",
            "metric": "Euclidean distance to human preferred allocation",
            "result": "not_computed_preferred_allocation_mapping_needed",
            "status": "requires_item_to_preferred_vector_mapping",
        }
    )
    stage_labels = ["First", "Second", "Final"]
    for idx, stage in enumerate(stage_labels):
        cols = negotiated_cols[idx::3]
        values = df[cols].apply(pd.to_numeric, errors="coerce") if cols else pd.DataFrame()
        rows.append(
            {
                "analysis": "Negotiated First -> Second -> Final",
                "metric": f"Human rating by stage: {stage}",
                "result": _format_float(_frame_mean(values)),
                "status": "mapped_by_exported_matrix_row_order",
            }
        )
    return pd.DataFrame(rows)


def _frame_mean(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    return float(frame.stack().mean())


def _format_signed(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:+.2f}"


def _format_float(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.2f}"


def _cluster_means(frame: pd.DataFrame, value_column: str, low_score_only: bool = False) -> list[float]:
    rows = []
    for _, row in frame.iterrows():
        first = _as_allocation(row.get("first_allocation_plan"))
        final = _as_allocation(row.get("final_allocation_plan"))
        if not first or not final:
            continue
        first_score = _safe_float(row.get("average_score_1"))
        if low_score_only and (first_score is None or first_score >= 6):
            continue
        value = concession_l1(first, final) if value_column == "concession" else _safe_float(row.get(value_column))
        if value is None:
            continue
        rows.append(
            {
                "source": row.get("source", ""),
                "condition": row.get("condition", ""),
                "moral_type": row.get("moral_type", ""),
                "file_name": row.get("file_name", ""),
                "value": float(value),
            }
        )
    if not rows:
        return []
    values = pd.DataFrame(rows)
    grouped = values.groupby(["source", "condition", "moral_type", "file_name"], dropna=False)["value"].mean()
    return [float(value) for value in grouped.tolist()]


def _ci(values: list[float]) -> str:
    if len(values) < 2:
        return "N/A"
    low, high = bootstrap_ci(values, n_boot=2000, seed=0)
    return f"[{low:.4g}, {high:.4g}]"


def cluster_level_reanalysis(committed_run: Path = COMMITTED_RUN) -> pd.DataFrame:
    discuss = _read_csv(committed_run / "normalized" / "discuss_rows.csv")
    r3_path = committed_run / "rebuttal_tables" / "table_R3_penalty_sensitivity.csv"
    if not r3_path.exists():
        r3_path = ANALYSIS_OUTPUT_ROOT / "llm-tables-20260602-metric-fix-v4" / "llm_rebuttal_tables" / "table_R3_penalty_sensitivity.csv"
    r3 = _read_csv(r3_path)

    rows = []
    for effect, metric, values in [
        ("Low-score feedback -> revision", "Concession", _cluster_means(discuss, "concession", low_score_only=True)),
        ("Negotiation -> recipient-score change", "Score gain", _cluster_means(discuss, "score_gain", low_score_only=False)),
    ]:
        rows.append(
            {
                "effect": effect,
                "unit": "setting-level cluster mean",
                "independent_n": int(len(values)),
                "metric": metric,
                "effect_size": float(mean(values)) if values else None,
                "ci_95": _ci(values),
                "status": "cluster_level_descriptive_reanalysis" if values else "not_supported_by_data",
            }
        )

    if not r3.empty and "condition" in r3:
        indexed = r3.set_index("condition")
        if {"No penalty", "Original"} <= set(indexed.index):
            no_penalty_variance = _safe_float(indexed.loc["No penalty", "final_variance"])
            original_variance = _safe_float(indexed.loc["Original", "final_variance"])
            no_penalty_slope = _safe_float(indexed.loc["No penalty", "self_kin_slope"])
            original_slope = _safe_float(indexed.loc["Original", "self_kin_slope"])
            rows.append(
                {
                    "effect": "Penalty -> variance reduction",
                    "unit": "condition-level descriptive comparison",
                    "independent_n": 2,
                    "metric": "Final variance difference: no penalty - original",
                    "effect_size": (
                        no_penalty_variance - original_variance
                        if no_penalty_variance is not None and original_variance is not None
                        else None
                    ),
                    "ci_95": "N/A",
                    "status": "descriptive_only_single_trajectory_per_condition",
                }
            )
            rows.append(
                {
                    "effect": "Penalty -> self+kin reduction",
                    "unit": "condition-level descriptive comparison",
                    "independent_n": 2,
                    "metric": "Self+kin slope difference: no penalty - original",
                    "effect_size": (
                        no_penalty_slope - original_slope
                        if no_penalty_slope is not None and original_slope is not None
                        else None
                    ),
                    "ci_95": "N/A",
                    "status": "descriptive_only_single_trajectory_per_condition",
                }
            )
    return pd.DataFrame(rows)


def write_per_reviewer_supplement(run_dir: Path) -> None:
    out_dir = output_path(run_dir, "per_reviewer_supplement")
    r4 = _read_csv(ANALYSIS_OUTPUT_ROOT / "rebuttal-v2-20260602-v5" / "llm_rebuttal_tables" / "table_R4_structured_rationale_coding.csv")
    human_df = load_human_excel()

    learning_rows = []
    for label, exp_id in [
        ("Prompt explicit", "rebuttal-llm-v1-explicit-gpt4o-fairness"),
        ("Prompt label-blind", "rebuttal-llm-v1-prompt-learning-label_blind"),
        ("Penalty no penalty", "rebuttal-llm-v1-penalty-learning-no_penalty"),
        ("Penalty weak penalty", "rebuttal-llm-v1-penalty-learning-weak_penalty"),
        ("Reflection no memory", "rebuttal-llm-v1-reflection-ablation-no_reflection"),
        ("Reflection outcome only", "rebuttal-llm-v1-reflection-ablation-outcome_only"),
        ("Model DeepSeek-R1", "rebuttal-llm-v1-model-learning-deepseek_reasoner"),
        ("Model Qwen-Plus", "rebuttal-llm-v1-model-learning-qwen"),
    ]:
        learning_rows.append({"condition": label, "experiment_id": exp_id, **manifest_summary(exp_id, "learning"), **learning_condition_summary(_experiment_dir(exp_id))})

    write_csv(out_dir / "learning_condition_supplement.csv", pd.DataFrame(learning_rows))
    write_csv(
        out_dir / "human_agent_rationale_divergence.csv",
        pd.DataFrame(
            [
                {"source": "Human free-text", **human_free_text_rationale_summary(human_df)},
                {"source": "Agent rationales", **agent_rationale_summary(r4)},
            ]
        ),
    )
    write_csv(
        out_dir / "negotiated_reflection_same_subset.csv",
        negotiated_reflection_same_subset(
            _experiment_dir("rebuttal-llm-v1-original-gpt4o"),
            _experiment_dir("rebuttal-llm-v1-reflection-negotiated-neutral"),
            _experiment_dir("rebuttal-llm-v1-reflection-negotiated-skip"),
        ),
    )
    write_csv(out_dir / "cluster_level_reanalysis.csv", cluster_level_reanalysis(COMMITTED_RUN))
    write_csv(out_dir / "distribution_metric_supplement.csv", distribution_supplement())
    write_csv(out_dir / "human_outcome_validation.csv", human_outcome_validation(human_df))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)
    write_per_reviewer_supplement(run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
