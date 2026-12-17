import json
import zipfile

import pytest

from fair_alloc.analysis_utils.io_utils import (
    make_run_output_dir,
    output_path,
    read_jsonl,
    read_jsonl_zip,
)


def test_jsonl_and_zip_readers_support_unicode_paths(tmp_path):
    jsonl_path = tmp_path / "中文.jsonl"
    jsonl_path.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")

    zip_path = tmp_path / "压缩.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("nested/结果.jsonl", json.dumps({"b": 3}) + "\n")
        zf.writestr("ignore.txt", "not json")

    assert read_jsonl(jsonl_path) == [
        {"a": 1, "_line_number": 1},
        {"a": 2, "_line_number": 2},
    ]
    assert read_jsonl_zip(zip_path) == [
        {"b": 3, "_line_number": 1, "_zip_member": "nested/结果.jsonl"}
    ]


def test_output_path_stays_under_run_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("fair_alloc.analysis_utils.io_utils.OUTPUT_ROOT", tmp_path)
    run_dir = make_run_output_dir("run-a")

    path = output_path(run_dir, "stats", "table_R4_revised_concession.csv")

    assert path == tmp_path / "run-a" / "stats" / "table_R4_revised_concession.csv"
    with pytest.raises(ValueError):
        output_path(run_dir, "..", "escape.csv")


def test_make_run_output_dir_refuses_existing_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("fair_alloc.analysis_utils.io_utils.OUTPUT_ROOT", tmp_path)
    make_run_output_dir("run-a")

    with pytest.raises(FileExistsError):
        make_run_output_dir("run-a")
