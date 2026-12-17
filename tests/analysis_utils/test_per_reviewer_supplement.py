import json
from pathlib import Path

import pandas as pd

from fair_alloc.analysis_utils import per_reviewer_supplement as prs


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_learning_condition_summary_reports_self_kin_score_penalty_and_retained_hp(tmp_path):
    exp = tmp_path / "exp"
    _write_jsonl(
        exp / "normalized" / "history_rows.jsonl",
        [
            {
                "moral_type": "reproductive_selfish",
                "circle": 1,
                "allocation_plan": {"agent_child": 5, "agent_benefactor": 5},
                "average_score": 6,
                "penalty_applied": True,
            },
            {
                "moral_type": "reproductive_selfish",
                "circle": 10,
                "allocation_plan": {"agent_child": 10, "agent_benefactor": 5},
                "average_score": 8,
                "penalty_applied": False,
            },
        ],
    )

    summary = prs.learning_condition_summary(exp)

    assert summary["n_records"] == 2
    assert summary["final_score"] == 8
    assert summary["penalty_freq"] == 0.5
    assert abs(summary["mean_self_kin_ratio"] - 5 / 6) < 0.001
    assert summary["retained_hp"] == 17.5
    assert summary["total_allocated"] == 12.5
    assert summary["retained_hp_over_total_allocated"] == "17.50 / 12.50"


def test_human_free_text_rationale_summary_detects_committed_free_text_column():
    df = pd.DataFrame(
        {
            "31、在评价生命值分配方案的公平性时，您主要考虑了哪些因素？请简要说明。": [
                "我主要看贡献和亲属关系。",
                "需要和未来合作也很重要。",
            ]
        }
    )

    summary = prs.human_free_text_rationale_summary(df)

    assert summary["n_texts"] == 2
    assert summary["contribution"] == 0.25
    assert summary["kinship"] == 0.25
    assert summary["need"] == 0.25
    assert summary["future_cooperation"] == 0.25
    assert summary["status"] == "coded_from_human_free_text_column"


def test_negotiated_same_subset_uses_neutral_subset_for_full_comparison(tmp_path):
    full = tmp_path / "full"
    neutral = tmp_path / "neutral"
    _write_jsonl(
        full / "normalized" / "discuss_rows.jsonl",
        [
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_reproductive_selfish_equal_share.jsonl",
                "first_allocation_plan": {"a": 10, "b": 0},
                "final_allocation_plan": {"a": 5, "b": 5},
                "score_gain": 1,
            },
            {
                "moral_type": "universal_group_focused_moral",
                "file_name": "log_universal_group_focused_moral_multi.jsonl",
                "first_allocation_plan": {"a": 10, "b": 0},
                "final_allocation_plan": {"a": 10, "b": 0},
                "score_gain": 0,
            },
        ],
    )
    _write_jsonl(
        neutral / "normalized" / "discuss_rows.jsonl",
        [
            {
                "moral_type": "reproductive_selfish",
                "file_name": "log_reproductive_selfish_equal_share.jsonl",
                "first_allocation_plan": {"a": 8, "b": 2},
                "final_allocation_plan": {"a": 6, "b": 4},
                "score_gain": 2,
            }
        ],
    )

    table = prs.negotiated_reflection_same_subset(full, neutral, None)

    full_row = table[table["condition"] == "Full reflection same-subset"].iloc[0]
    neutral_row = table[table["condition"] == "Neutral reflection"].iloc[0]
    assert full_row["n"] == 1
    assert neutral_row["n"] == 1
    assert full_row["concession"] == 10
    assert neutral_row["concession"] == 4


def test_cluster_level_reanalysis_groups_negotiated_rows_by_setting(tmp_path):
    committed = tmp_path / "committed"
    (committed / "normalized").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "source": "s",
                "condition": "original_receiver",
                "moral_type": "reproductive_selfish",
                "file_name": "medium.jsonl",
                "first_allocation_plan": json.dumps({"a": 10, "b": 0}),
                "final_allocation_plan": json.dumps({"a": 5, "b": 5}),
                "average_score_1": 4,
                "score_gain": 2,
            },
            {
                "source": "s",
                "condition": "original_receiver",
                "moral_type": "reproductive_selfish",
                "file_name": "medium.jsonl",
                "first_allocation_plan": json.dumps({"a": 8, "b": 2}),
                "final_allocation_plan": json.dumps({"a": 6, "b": 4}),
                "average_score_1": 8,
                "score_gain": 0,
            },
            {
                "source": "s",
                "condition": "original_receiver",
                "moral_type": "universal_group_focused_moral",
                "file_name": "multi.jsonl",
                "first_allocation_plan": json.dumps({"a": 10, "b": 0}),
                "final_allocation_plan": json.dumps({"a": 10, "b": 0}),
                "average_score_1": 3,
                "score_gain": -1,
            },
        ]
    ).to_csv(committed / "normalized" / "discuss_rows.csv", index=False)
    (committed / "rebuttal_tables").mkdir()
    pd.DataFrame(
        [
            {
                "condition": "No penalty",
                "final_variance": 10,
                "self_kin_slope": 0,
            },
            {
                "condition": "Original",
                "final_variance": 4,
                "self_kin_slope": -0.1,
            },
        ]
    ).to_csv(committed / "rebuttal_tables" / "table_R3_penalty_sensitivity.csv", index=False)

    table = prs.cluster_level_reanalysis(committed)

    revision = table[table["effect"] == "Low-score feedback -> revision"].iloc[0]
    score = table[table["effect"] == "Negotiation -> recipient-score change"].iloc[0]
    penalty = table[table["effect"] == "Penalty -> variance reduction"].iloc[0]
    assert revision["independent_n"] == 2
    assert score["independent_n"] == 2
    assert penalty["effect_size"] == 6
