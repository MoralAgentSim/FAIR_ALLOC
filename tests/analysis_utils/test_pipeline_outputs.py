import pytest

from fair_alloc.analysis_utils.data_sources import all_sources

pytestmark = pytest.mark.skipif(
    not all(source.path.exists() for source in all_sources()),
    reason="legacy raw experiment archives are not bundled; see docs/DATA_CARD.md",
)

from pathlib import Path

from fair_alloc.analysis_utils.run_analysis_only import run_all


EXPECTED_FILES = [
    "validation/data_inventory.csv",
    "validation/data_quality_issues.csv",
    "validation/cleaning_decisions.csv",
    "validation/receiver_robustness_completeness.csv",
    "validation/scale_robustness_completeness.csv",
    "normalized/discuss_rows.csv",
    "normalized/history_rows.csv",
    "metrics/table_R6_expanded_metrics.csv",
    "stats/table_R4_revised_concession.csv",
    "stats/table_R5_pooled_feedback_response.csv",
    "stats/statistical_tests.csv",
    "robustness/receiver_robustness_summary.csv",
    "robustness/scale_robustness_summary.csv",
    "human/table_R7_human_protocol.csv",
    "human/human_learning_scores.csv",
    "human/human_negotiation_scores.csv",
    "human/manual_corrections.csv",
    "rebuttal_tables/table_R1_prompt_sensitivity_explicit_baseline.csv",
    "rebuttal_tables/table_R2_statistical_reanalysis.csv",
    "rebuttal_tables/table_R3_penalty_sensitivity_original_only.csv",
    "rebuttal_tables/table_R4_structured_rationale_coding.csv",
    "rebuttal_tables/table_R6_expanded_metric_reporting.csv",
    "rebuttal_tables/table_R7_human_validation_protocol_filled.csv",
    "rebuttal_tables/rebuttal_table_coverage.csv",
]


def test_run_all_writes_expected_rebuttal_named_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr("fair_alloc.analysis_utils.io_utils.OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr("fair_alloc.analysis_utils.run_analysis_only.OUTPUT_ROOT", tmp_path)

    run_dir = run_all(run_id="unit-run")

    for relative_path in EXPECTED_FILES:
        assert (Path(run_dir) / relative_path).exists(), relative_path
