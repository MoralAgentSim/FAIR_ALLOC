"""Minimal integrity checks for the bundled public inputs."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NORM = ROOT / "results" / "fairness_audit" / "01_normalized"

REQUIRED_NORMALIZED = [
    "learning_decisions.csv",
    "negotiation_allocations.csv",
    "negotiation_episodes.csv",
    "negotiation_scores.csv",
    "human_ratings_long.csv",
    "runs.csv",
]


def test_required_normalized_tables_present():
    for name in REQUIRED_NORMALIZED:
        path = NORM / name
        assert path.is_file(), f"missing {path}"
        df = pd.read_csv(path)
        assert len(df) > 0, f"empty {name}"


def test_human_survey_is_anonymized():
    survey = pd.read_csv(ROOT / "data" / "human" / "human_ratings_survey.csv")
    assert len(survey) == 101
    for col in ["提交答卷时间", "所用时间", "来源", "来源详情", "来自IP"]:
        assert col in survey.columns
        assert survey[col].isna().all(), f"identifier column {col} is not empty"
    assert not any("简要说明" in str(c) for c in survey.columns)


def test_frozen_followup_inputs_present():
    fresh = ROOT / "data" / "rebuttal_final" / "profile_followup"
    for name in [
        "hidden_learning_run_distribution.csv",
        "profile_check_details.csv",
        "manifest.json",
    ]:
        assert (fresh / name).is_file(), f"missing {name}"
