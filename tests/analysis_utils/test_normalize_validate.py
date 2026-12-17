import pytest

from fair_alloc.analysis_utils.data_sources import all_sources

pytestmark = pytest.mark.skipif(
    not all(source.path.exists() for source in all_sources()),
    reason="legacy raw experiment archives are not bundled; see docs/DATA_CARD.md",
)

from fair_alloc.analysis_utils.normalize import normalize_discuss_row, normalize_history_row
from fair_alloc.analysis_utils.validate_data import collect_validation_outputs


def test_normalize_discuss_handles_nested_reflection_and_case_variants():
    row = {
        "Type": "kin_focused_moral",
        "Contribution_level": "agent_1: 20%",
        "Round": 1,
        "First_allocation_plan": {"agent_2": 1},
        "Second_allocation_plan": {"agent_2": 2},
        "Final_allocation_plan": {"agent_2": 3},
        "Scores_1": {"2": 5},
        "Scores_2": {"2": 7},
        "Average_score_1": 5,
        "Average_score_2": 7,
        "Reflection": {
            "Causal_reasoning": "because",
            "Reflection_on_action": "reflect",
            "Future_inspiration": "future",
        },
    }

    normalized = normalize_discuss_row(row, source="s", condition="random_receiver", file_name="f")

    assert normalized["moral_type"] == "kin_focused_moral"
    assert normalized["contribution_level"] == "agent_1: 20%"
    assert normalized["causal_reasoning"] == "because"
    assert normalized["is_valid_for_allocation_metrics"] is True
    assert normalized["is_valid_for_reflection_analysis"] is True


def test_normalize_history_marks_zero_allocation_and_reflection():
    row = {
        "circle": 2,
        "Type": "reproductive_selfish",
        "Allocation_plan": {},
        "Scores": {"child": 5},
        "Average_Score": 5,
        "Causal_Reasoning": {},
        "Reflection_on_Action": {},
        "Future_Inspiration": {},
    }

    normalized = normalize_history_row(row, source="s", condition="selfish_receiver_history")

    assert normalized["is_valid_for_allocation_metrics"] is False
    assert normalized["is_valid_for_reflection_analysis"] is False
    assert "zero_allocation" in normalized["issue_codes"]
    assert "empty_reflection" in normalized["issue_codes"]


def test_validation_detects_known_committed_data_issues():
    outputs = collect_validation_outputs()
    issues = outputs["data_quality_issues"]
    issue_codes = set(issues["issue_code"].tolist())

    assert "empty_final_allocation" in issue_codes
    assert "duplicate_round" in issue_codes
    assert "empty_reflection" in issue_codes
