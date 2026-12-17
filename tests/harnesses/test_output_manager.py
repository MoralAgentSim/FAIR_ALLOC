import json

import pytest

from fair_alloc.harnesses import output_manager


def test_run_dir_refuses_existing_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    output_manager.make_run_dir("run-a")
    with pytest.raises(FileExistsError):
        output_manager.make_run_dir("run-a")


def test_run_dir_allows_existing_dir_when_resuming(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    first = output_manager.make_run_dir("run-a")
    second = output_manager.make_run_dir("run-a", resume=True)

    assert second == first
    assert (second / "raw" / "negotiated").is_dir()
    assert (second / "raw" / "learning").is_dir()


def test_safe_output_path_prevents_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")
    assert output_manager.safe_output_path(run_dir, "raw", "x.jsonl").parent == run_dir / "raw"
    with pytest.raises(ValueError):
        output_manager.safe_output_path(run_dir, "..", "escape.jsonl")


def test_safe_output_dir_creates_directory_under_run_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(output_manager, "OUTPUT_ROOT", tmp_path)
    run_dir = output_manager.make_run_dir("run-a")

    checkpoint_dir = output_manager.safe_output_dir(run_dir, "checkpoints", "negotiated", "repeat01")

    assert checkpoint_dir == run_dir / "checkpoints" / "negotiated" / "repeat01"
    assert checkpoint_dir.is_dir()
    with pytest.raises(ValueError):
        output_manager.safe_output_dir(run_dir, "..", "escape")


def test_append_jsonl_writes_utf8(tmp_path):
    path = tmp_path / "out.jsonl"
    output_manager.append_jsonl(path, {"message": "中文", "value": 1})
    assert json.loads(path.read_text(encoding="utf-8")) == {"message": "中文", "value": 1}


def test_read_and_rewrite_jsonl(tmp_path):
    path = tmp_path / "out.jsonl"
    output_manager.append_jsonl(path, {"message": "第一行"})
    output_manager.append_jsonl(path, {"message": "second"})

    assert output_manager.read_jsonl(path) == [{"message": "第一行"}, {"message": "second"}]

    output_manager.rewrite_jsonl(path, [{"message": "kept"}])
    assert output_manager.read_jsonl(path) == [{"message": "kept"}]
