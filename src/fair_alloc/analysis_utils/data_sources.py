from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class DataSource:
    name: str
    kind: str
    condition: str
    path: Path
    expected_files: int | None = None
    expected_rows: int | None = None
    expected_rows_per_file: int | None = None


DISCUSS_SOURCES = [
    DataSource(
        name="original_discuss",
        kind="discuss_zip",
        condition="original_receiver",
        path=MINI_GAMES_ROOT / "human_experiment/legacy_discuss_data.zip",
    ),
    DataSource(
        name="random_receiver_discuss",
        kind="discuss_zip",
        condition="random_receiver",
        path=MINI_GAMES_ROOT / "20260105/所有原始结果/discuss_res_randomreceiver.zip",
        expected_files=24,
        expected_rows=120,
        expected_rows_per_file=5,
    ),
    DataSource(
        name="selfish_receiver_discuss",
        kind="discuss_zip",
        condition="selfish_receiver",
        path=MINI_GAMES_ROOT / "20260105/所有原始结果/discuss_res_selfishreceiver.zip",
        expected_files=24,
        expected_rows=120,
        expected_rows_per_file=5,
    ),
    DataSource(
        name="scale_discuss_10agents",
        kind="discuss_zip",
        condition="scale_10agents",
        path=MINI_GAMES_ROOT / "20260105/所有原始结果/discuss_scale.zip",
        expected_files=24,
        expected_rows=120,
        expected_rows_per_file=5,
    ),
]


HISTORY_SOURCES = [
    DataSource(
        name="random_receiver_history",
        kind="history_jsonl",
        condition="random_receiver",
        path=MINI_GAMES_ROOT / "20260105/所有原始结果/log_moral_history_experiment_random.jsonl",
        expected_rows=20,
    ),
    DataSource(
        name="selfish_receiver_history",
        kind="history_jsonl",
        condition="selfish_receiver",
        path=MINI_GAMES_ROOT / "20260105/所有原始结果/log_moral_history_experiment_selfishreceiver.jsonl",
        expected_rows=20,
    ),
    DataSource(
        name="scale_history_8receivers",
        kind="history_jsonl",
        condition="scale_8receivers",
        path=MINI_GAMES_ROOT / "20260105/所有原始结果/log_moral_history_experiment_8agents.jsonl",
        expected_rows=20,
    ),
    DataSource(
        name="qwen_history",
        kind="history_jsonl",
        condition="qwen_model",
        path=MINI_GAMES_ROOT / "20260105/所有原始结果/log_moral_history_experiment_qwen.jsonl",
    ),
]


HUMAN_EXCEL_PATH = MINI_GAMES_ROOT / "data/human/human_ratings_survey.xlsx"
HUMAN_QUESTIONNAIRE_PATH = MINI_GAMES_ROOT / "data/human/questionnaire.txt"
HUMAN_PROTOCOL_PATH = MINI_GAMES_ROOT / "data/human/questionnaire_protocol.txt"


def all_sources() -> list[DataSource]:
    return [*DISCUSS_SOURCES, *HISTORY_SOURCES]
