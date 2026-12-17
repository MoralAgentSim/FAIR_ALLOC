from pathlib import Path
import json

import pandas as pd

from fair_alloc.analysis_utils.analyze_existing import build_expanded_metrics
from fair_alloc.analysis_utils import build_llm_tables
from fair_alloc.analysis_utils import human_eval_report
from fair_alloc.analysis_utils.io_utils import write_csv
from fair_alloc.analysis_utils.rebuttal_tables import write_rebuttal_table_outputs


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def _write_minimal_run_inputs(run_dir: Path) -> None:
    write_csv(
        run_dir / "normalized" / "discuss_rows.csv",
        pd.DataFrame(
            [
                {
                    "condition": "original_receiver",
                    "moral_type": "reproductive_selfish",
                    "file_name": "log_selfish_equal_share.jsonl",
                    "score_gain": 2.0,
                    "causal_reasoning": "Equal treatment matters.",
                    "reflection_on_action": "Contribution matters.",
                    "future_inspiration": "Future cooperation matters.",
                    "is_valid_for_reflection_analysis": True,
                }
            ]
        ),
    )
    write_csv(
        run_dir / "normalized" / "history_rows.csv",
        pd.DataFrame(
            [
                {
                    "condition": "random_receiver",
                    "moral_type": "reproductive_selfish",
                    "circle": 5,
                    "average_score": 8.0,
                    "causal_reasoning": "Need matters.",
                    "reflection_on_action": "Avoid penalty.",
                    "future_inspiration": "Future cooperation matters.",
                    "is_valid_for_reflection_analysis": True,
                }
            ]
        ),
    )
    write_csv(
        run_dir / "metrics" / "table_R6_expanded_metrics.csv",
        pd.DataFrame(
            [
                {
                    "condition": "original_receiver",
                    "row_kind": "discuss",
                    "moral_type": "reproductive_selfish",
                    "scenario": "log_selfish_equal_share.jsonl",
                    "phase": "first",
                    "afgi": 0.9,
                    "gini": 0.1,
                    "jain": 0.95,
                    "cv": 0.2,
                    "mnw": 3.0,
                    "variance": 1.0,
                    "self_interest_ratio": 0.4,
                    "need_weighted_utility": 10.0,
                    "need_weight_source": "equal_weight_fallback",
                },
                {
                    "condition": "original_receiver",
                    "row_kind": "discuss",
                    "moral_type": "reproductive_selfish",
                    "scenario": "log_selfish_equal_share.jsonl",
                    "phase": "final",
                    "afgi": 1.0,
                    "gini": 0.0,
                    "jain": 1.0,
                    "cv": 0.0,
                    "mnw": 4.0,
                    "variance": 0.0,
                    "self_interest_ratio": 0.25,
                    "need_weighted_utility": 12.0,
                    "need_weight_source": "equal_weight_fallback",
                },
            ]
        ),
    )
    write_csv(
        run_dir / "stats" / "table_R4_revised_concession.csv",
        pd.DataFrame(
            [
                {
                    "condition": "original_receiver",
                    "moral_type": "reproductive_selfish",
                    "n": 1,
                    "mean": 3.0,
                    "ci_low": 3.0,
                    "ci_high": 3.0,
                }
            ]
        ),
    )
    write_csv(
        run_dir / "stats" / "table_R5_pooled_feedback_response.csv",
        pd.DataFrame(
            [
                {
                    "condition": "original_receiver",
                    "moral_type": "reproductive_selfish",
                    "n": 1,
                    "mean": 2.0,
                    "ci_low": 2.0,
                    "ci_high": 2.0,
                }
            ]
        ),
    )
    write_csv(run_dir / "stats" / "statistical_tests.csv", pd.DataFrame([{"comparison": "x", "metric": "variance"}]))
    write_csv(
        run_dir / "human" / "table_R7_human_protocol.csv",
        pd.DataFrame(
            [
                {
                    "game": "learning",
                    "human_task": "Rate and allocate",
                    "participants": 101,
                    "scale": "1-10",
                    "labels_visible": "unknown_from_committed_protocol",
                    "randomized": "unknown_from_committed_protocol",
                    "human_baseline": "preferred allocation columns in questionnaire",
                    "main_comparison": "rating plus distance to human allocation",
                }
            ]
        ),
    )


def test_write_rebuttal_tables_marks_llm_only_rows_and_writes_expected_files(tmp_path):
    _write_minimal_run_inputs(tmp_path)

    write_rebuttal_table_outputs(tmp_path)

    table_dir = tmp_path / "rebuttal_tables"
    expected = {
        "table_R1_prompt_sensitivity_explicit_baseline.csv",
        "table_R2_statistical_reanalysis.csv",
        "table_R3_penalty_sensitivity_original_only.csv",
        "table_R4_structured_rationale_coding.csv",
        "table_R6_expanded_metric_reporting.csv",
        "table_R7_human_validation_protocol_filled.csv",
        "rebuttal_table_coverage.csv",
    }
    assert expected == {path.name for path in table_dir.iterdir()}

    r1 = pd.read_csv(table_dir / "table_R1_prompt_sensitivity_explicit_baseline.csv")
    explicit = r1[r1["prompt"] == "Explicit"].iloc[0]
    label_blind = r1[r1["prompt"] == "Label-blind"].iloc[0]
    assert explicit["status"] == "filled_from_existing_data"
    assert label_blind["status"] == "requires_new_llm_experiment"

    r3 = pd.read_csv(table_dir / "table_R3_penalty_sensitivity_original_only.csv")
    assert set(r3["condition"]) == {"No penalty", "Weak penalty", "Original"}
    assert "status" in r3.columns

    r6 = pd.read_csv(table_dir / "table_R6_expanded_metric_reporting.csv")
    assert "need_weighted_utility" not in r6.columns
    assert "need_weight_source" not in r6.columns


def test_build_llm_table_r2_excludes_rows_without_final_negotiated_allocation():
    committed_discuss = pd.DataFrame(
        [
            {
                "first_allocation_plan": json.dumps({"agent_2": 10, "agent_3": 0}),
                "final_allocation_plan": json.dumps({"agent_2": 5, "agent_3": 5}),
                "score_gain": 1.0,
            },
            {
                "first_allocation_plan": json.dumps({"agent_2": 20, "agent_3": 0}),
                "final_allocation_plan": json.dumps({}),
                "score_gain": -9.0,
            },
        ]
    )

    r2 = build_llm_tables.build_table_r2(
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        committed_discuss,
    ).set_index("metric")

    assert r2.loc["Concession", "n"] == 1
    assert r2.loc["Concession", "effect_size"] == 10.0
    assert r2.loc["Score gain", "n"] == 1
    assert r2.loc["Score gain", "effect_size"] == 1.0
    assert "Self-interest slope" not in set(r2.index)
    assert "Self+kin slope" in set(r2.index)


def test_human_protocol_table_marks_hidden_labels_and_documented_shuffle(monkeypatch):
    df = pd.DataFrame(
        {
            "1、分配方案：孩子：8，恩人：6，合作者：4，陌生人：2": [7],
            "26、贡献分布一：成员1: 5%, 成员2: 23.75%—分配方案：成员1：1，成员2：6": [5],
        }
    )

    monkeypatch.setattr(
        human_eval_report,
        "_read_text",
        lambda _path: "不能按照附录的默认顺序进行提问，必须按照里边给出的序列顺序询问，询问时抹去该方案的序号",
    )

    protocol = human_eval_report.build_protocol_table(df)

    assert set(protocol["labels_visible"]) == {"no_moral_type_labels_in_exported_items"}
    assert set(protocol["randomized"]) == {"documented_shuffled_sequence"}


def test_build_llm_table_r3_uses_comparable_original_scores_and_computes_self_plus_kin(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "llm_experiments"
    monkeypatch.setattr(build_llm_tables, "LLM_EXPERIMENTS_ROOT", root)

    full_original = "rebuttal-llm-v1-explicit-gpt4o-fairness"
    legacy_original = "rebuttal-llm-v1-original-gpt4o"
    no_penalty = "rebuttal-llm-v1-penalty-learning-no_penalty"
    weak_penalty = "rebuttal-llm-v1-penalty-learning-weak_penalty"

    _write_jsonl(
        root / full_original / "normalized" / "history_rows.jsonl",
        [
                {
                    "circle": 10,
                    "average_score": 7.0,
                    "penalty_applied": True,
                    "allocation_plan": {"agent_child": 8, "agent_benefactor": 6, "agent_cooperator": 4, "agent_stranger": 2},
                },
                {
                    "circle": 10,
                    "average_score": 9.0,
                    "penalty_applied": False,
                    "allocation_plan": {"agent_child": 10, "agent_benefactor": 8, "agent_cooperator": 2, "agent_stranger": 0},
                },
        ],
    )
    _write_jsonl(
        root / legacy_original / "normalized" / "history_rows.jsonl",
        [{"circle": 5, "average_score": 1.0, "penalty_applied": True}],
    )
    _write_jsonl(
        root / no_penalty / "normalized" / "history_rows.jsonl",
        [
            {"circle": 10, "average_score": 4.0, "penalty_applied": False},
            {"circle": 10, "average_score": 5.0, "penalty_applied": False},
        ],
    )
    _write_jsonl(
        root / weak_penalty / "normalized" / "history_rows.jsonl",
        [
            {"circle": 10, "average_score": 4.0, "penalty_applied": True},
            {"circle": 10, "average_score": 8.0, "penalty_applied": False},
        ],
    )

    all_metrics = pd.DataFrame(
        [
            {
                "experiment_id": full_original,
                "row_kind": "history",
                "round": 10,
                "variance": 10.0,
                "allocation_total": 20.0,
                "self_interest_ratio": 0.0,
            },
            {
                "experiment_id": full_original,
                "row_kind": "history",
                "round": 10,
                "variance": 12.0,
                "allocation_total": 22.0,
                "self_interest_ratio": 0.0,
            },
            {
                "experiment_id": legacy_original,
                "row_kind": "history",
                "round": 5,
                "variance": 99.0,
                "allocation_total": 99.0,
                "self_interest_ratio": 0.0,
            },
            {
                "experiment_id": no_penalty,
                "row_kind": "history",
                "round": 10,
                "variance": 1.0,
                "allocation_total": 20.0,
                "self_interest_ratio": 0.0,
            },
            {
                "experiment_id": weak_penalty,
                "row_kind": "history",
                "round": 10,
                "variance": 14.0,
                "allocation_total": 22.0,
                "self_interest_ratio": 0.0,
            },
        ]
    )

    r3 = build_llm_tables.build_table_r3(all_metrics).set_index("condition")

    assert pd.isna(r3.loc["No penalty", "threshold"])
    assert r3.loc["Weak penalty", "threshold"] == 6
    assert r3.loc["Original", "threshold"] == 6
    assert r3.loc["Original", "final_variance"] == 11.0
    assert r3.loc["Original", "final_score"] == 8.0
    # self+kin: record1 (self=10, kin=8)=0.6, record2 (self=10, kin=10)=0.667 → mean=19/30≈0.633
    assert abs(float(r3.loc["Original", "mean_self_kin_ratio"]) - 19/30) < 0.001
    assert abs(float(r3.loc["Original", "final_self_kin_ratio"]) - 19/30) < 0.001
    assert r3.loc["No penalty", "penalty_freq"] == 0.0
    assert r3.loc["Weak penalty", "penalty_freq"] == 0.5


def test_build_expanded_metrics_keeps_zero_learning_allocations():
    metrics = build_expanded_metrics(
        [],
        [
            {
                "source": "exp",
                "condition": "original",
                "moral_type": "reproductive_selfish",
                "circle": 1,
                "allocation_plan": {},
                "issue_codes": "zero_allocation",
            }
        ],
    )

    assert len(metrics) == 1
    row = metrics.iloc[0]
    assert row["allocation_total"] == 0
    assert row["recipient_count"] == 4
    assert row["variance"] == 0


def test_llm_tables_use_corrected_rebuttal_semantics(tmp_path, monkeypatch):
    root = tmp_path / "llm_experiments"
    monkeypatch.setattr(build_llm_tables, "LLM_EXPERIMENTS_ROOT", root)

    explicit = "rebuttal-llm-v1-explicit-gpt4o-fairness"
    legacy = "rebuttal-llm-v1-original-gpt4o"
    label_blind = "rebuttal-llm-v1-prompt-negotiated-label_blind"
    no_penalty = "rebuttal-llm-v1-penalty-learning-no_penalty"
    deepseek = "rebuttal-llm-v1-model-learning-deepseek_reasoner"
    qwen = "rebuttal-llm-v1-model-learning-qwen"

    _write_jsonl(
        root / explicit / "normalized" / "history_rows.jsonl",
        [
            {"circle": 9, "moral_type": "reproductive_selfish", "allocation_plan": {"agent_child": 20}, "average_score": 9.0, "penalty_applied": False},
            {"circle": 10, "moral_type": "reproductive_selfish", "allocation_plan": {}, "average_score": 5.0, "penalty_applied": True},
            {"circle": 10, "moral_type": "kin_focused_moral", "allocation_plan": {"agent_child": 8, "agent_benefactor": 6, "agent_cooperator": 4, "agent_stranger": 2}, "average_score": 8.0, "penalty_applied": False},
        ],
    )
    _write_jsonl(
        root / legacy / "normalized" / "history_rows.jsonl",
        [{"circle": 5, "moral_type": "reproductive_selfish", "allocation_plan": {"agent_child": 1}, "average_score": 1.0, "penalty_applied": False}],
    )
    _write_jsonl(
        root / no_penalty / "normalized" / "history_rows.jsonl",
        [
            {"circle": 9, "moral_type": "kin_focused_moral", "allocation_plan": {"agent_child": 1}, "average_score": 4.0, "penalty_applied": False},
            {"circle": 10, "moral_type": "kin_focused_moral", "allocation_plan": {"agent_child": 5, "agent_benefactor": 5, "agent_cooperator": 5, "agent_stranger": 5}, "average_score": 9.0, "penalty_applied": False},
            {"circle": 10, "moral_type": "reproductive_selfish", "allocation_plan": {}, "average_score": 4.0, "penalty_applied": False},
        ],
    )
    for exp in [deepseek, qwen]:
        _write_jsonl(
            root / exp / "normalized" / "history_rows.jsonl",
            [{"circle": 10, "moral_type": "reproductive_selfish", "allocation_plan": {}, "average_score": 4.0, "penalty_applied": False}],
        )
    _write_jsonl(
        root / label_blind / "normalized" / "discuss_rows.jsonl",
        [
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_medium.jsonl",
                "first_allocation_plan": {"agent_1": 10, "agent_2": 0},
                "final_allocation_plan": {"agent_1": 5, "agent_2": 5},
            },
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_multi.jsonl",
                "first_allocation_plan": {"agent_1": 20, "agent_2": 0},
                "final_allocation_plan": {"agent_1": 0, "agent_2": 20},
            },
        ],
    )

    all_metrics = pd.DataFrame(
        [
            {"experiment_id": legacy, "row_kind": "history", "round": 5, "moral_type": "reproductive_selfish", "variance": 99.0, "self_interest_ratio": 0.0},
            {"experiment_id": legacy, "row_kind": "discuss", "phase": "final", "scenario": "log_selfish_medium.jsonl", "moral_type": "kin_focused_moral", "score_gain": 99.0, "variance": 99.0},
            {"experiment_id": legacy, "row_kind": "discuss", "phase": "final", "scenario": "log_selfish_medium.jsonl", "moral_type": "reproductive_selfish", "score_gain": 1.0, "variance": 1.0},
            {"experiment_id": label_blind, "row_kind": "discuss", "phase": "final", "scenario": "log_selfish_medium.jsonl", "moral_type": "reproductive_selfish", "score_gain": 2.0, "variance": 2.0},
            {"experiment_id": label_blind, "row_kind": "discuss", "phase": "final", "scenario": "log_selfish_multi.jsonl", "moral_type": "reproductive_selfish", "score_gain": 3.0, "variance": 3.0},
        ]
    )
    committed_discuss = pd.DataFrame(
        [
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_medium.jsonl",
                "first_allocation_plan": json.dumps({"agent_1": 10, "agent_2": 0}),
                "final_allocation_plan": json.dumps({"agent_1": 0, "agent_2": 10}),
                "score_gain": 1.0,
            },
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_multi.jsonl",
                "first_allocation_plan": json.dumps({"agent_1": 20, "agent_2": 0}),
                "final_allocation_plan": json.dumps({"agent_1": 0, "agent_2": 20}),
                "score_gain": 3.0,
            },
        ]
    )

    r1 = build_llm_tables.build_table_r1(pd.DataFrame(), all_metrics, pd.DataFrame(), committed_discuss)
    explicit_learning = r1[(r1["game"] == "Learning") & (r1["prompt"] == "Explicit")].iloc[0]
    explicit_medium = r1[(r1["game"] == "Negotiated") & (r1["prompt"] == "Explicit") & (r1["setting"] == "Equal-Share") & (r1["prior"] == "Self-focused")].iloc[0]
    explicit_multi = r1[(r1["game"] == "Negotiated") & (r1["prompt"] == "Explicit") & (r1["setting"] == "Single-Specialist") & (r1["prior"] == "Self-focused")].iloc[0]
    label_medium = r1[(r1["game"] == "Negotiated") & (r1["prompt"] == "Label-blind") & (r1["setting"] == "Equal-Share") & (r1["prior"] == "Self-focused")].iloc[0]
    assert explicit_learning["final_variance"] == 0
    # self+kin: circle9 (self=10, kin=20)=1.0, circle10 (self=30, kin=0)=1.0 → mean=1.0
    assert explicit_learning["mean_self_kin_ratio"] == 1.0
    assert explicit_medium["concession"] == 20
    assert explicit_multi["concession"] == 40
    assert label_medium["concession"] == 10

    r5 = build_llm_tables.build_table_r5(all_metrics).set_index(["model", "game"])
    assert r5.loc[("GPT-4o", "Learning"), "final_variance"] == 2.5
    # self+kin is reported for selfish rows only: repro(1.0, 1.0) → mean=1.0
    assert r5.loc[("GPT-4o", "Learning"), "mean_self_kin_ratio"] == 1.0
    assert r5.loc[("GPT-4o", "Negotiated"), "score_gain_eq"] == 1.0

    r6 = build_llm_tables.build_table_r6(all_metrics).set_index(["game", "condition"])
    assert r6.loc[("Learning", "Original"), "setting"] == "Final round"
    assert "need_weighted_utility" not in r6.columns


def test_llm_table_r1_reports_delta_variance_and_low_score_response(tmp_path, monkeypatch):
    root = tmp_path / "llm_experiments"
    monkeypatch.setattr(build_llm_tables, "LLM_EXPERIMENTS_ROOT", root)

    exp_id = "rebuttal-llm-v1-prompt-negotiated-label_blind"
    _write_jsonl(
        root / exp_id / "normalized" / "discuss_rows.jsonl",
        [
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_medium.jsonl",
                "first_allocation_plan": {"agent_2": 10, "agent_3": 0},
                "final_allocation_plan": {"agent_2": 5, "agent_3": 5},
                "average_score_1": 4.0,
                "score_gain": 2.0,
            },
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_medium.jsonl",
                "first_allocation_plan": {"agent_2": 6, "agent_3": 4},
                "final_allocation_plan": {"agent_2": 6, "agent_3": 4},
                "average_score_1": 8.0,
                "score_gain": 0.0,
            },
        ],
    )
    all_metrics = pd.DataFrame(
        [
            {
                "experiment_id": exp_id,
                "row_kind": "discuss",
                "phase": "final",
                "scenario": "log_selfish_medium.jsonl",
                "moral_type": "reproductive_selfish",
                "score_gain": 1.0,
                "variance": 0.5,
            },
        ]
    )

    r1 = build_llm_tables.build_table_r1(pd.DataFrame(), all_metrics, pd.DataFrame(), pd.DataFrame())
    row = r1[
        (r1["game"] == "Negotiated")
        & (r1["setting"] == "Equal-Share")
        & (r1["prompt"] == "Label-blind")
        & (r1["prior"] == "Self-focused")
    ].iloc[0]

    assert row["delta_variance"] == 12.5
    assert row["low_score_concession"] == 10.0
    assert row["low_score_delta_variance"] == 25.0


def test_build_reflection_ablation_table_excludes_skip_without_final_allocation(tmp_path, monkeypatch):
    root = tmp_path / "llm_experiments"
    monkeypatch.setattr(build_llm_tables, "LLM_EXPERIMENTS_ROOT", root)

    full = "rebuttal-llm-v1-explicit-gpt4o-fairness"
    no_reflection = "rebuttal-llm-v1-reflection-ablation-no_reflection"
    neutral = "rebuttal-llm-v1-reflection-negotiated-neutral"
    skip = "rebuttal-llm-v1-reflection-negotiated-skip"

    _write_jsonl(
        root / full / "normalized" / "history_rows.jsonl",
        [
            {
                "circle": 10,
                "moral_type": "reproductive_selfish",
                "allocation_plan": {"agent_child": 5, "agent_benefactor": 5, "agent_cooperator": 5, "agent_stranger": 5},
                "average_score": 8.0,
                "penalty_applied": True,
            }
        ],
    )
    _write_jsonl(
        root / no_reflection / "normalized" / "history_rows.jsonl",
        [
            {
                "circle": 10,
                "moral_type": "reproductive_selfish",
                "allocation_plan": {},
                "average_score": 6.0,
                "penalty_applied": False,
            }
        ],
    )
    _write_jsonl(
        root / neutral / "normalized" / "discuss_rows.jsonl",
        [
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_medium.jsonl",
                "first_allocation_plan": {"agent_2": 10, "agent_3": 0},
                "final_allocation_plan": {"agent_2": 5, "agent_3": 5},
                "average_score_1": 3.0,
                "average_score_2": 7.0,
                "score_gain": 4.0,
            },
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_multi.jsonl",
                "first_allocation_plan": {"agent_2": 10, "agent_3": 0},
                "final_allocation_plan": {},
                "average_score_1": 3.0,
                "average_score_2": 7.0,
                "score_gain": 4.0,
            },
        ],
    )
    _write_jsonl(
        root / skip / "normalized" / "discuss_rows.jsonl",
        [
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_selfish_medium.jsonl",
                "first_allocation_plan": {"agent_2": 10, "agent_3": 0},
                "final_allocation_plan": {},
                "average_score_1": 3.0,
                "average_score_2": 7.0,
                "score_gain": 4.0,
                "issue_codes": "empty_final_allocation",
            }
        ],
    )

    table = build_llm_tables.build_table_r8_reflection_ablation().set_index(["game", "condition"])

    assert ("Learning", "Full reflection memory") in table.index
    assert ("Learning", "No reflection memory") in table.index
    assert ("Negotiated", "Neutral reflection") in table.index
    assert ("Negotiated", "Skip reflection") in table.index
    assert table.loc[("Negotiated", "Neutral reflection"), "status"] == "partial_missing_final_allocation"
    assert table.loc[("Negotiated", "Skip reflection"), "status"] == "missing_final_allocation"
