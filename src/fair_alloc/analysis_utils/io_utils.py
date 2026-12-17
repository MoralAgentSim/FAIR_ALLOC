from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable
import zipfile

import pandas as pd


MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = MINI_GAMES_ROOT / "data/rebuttal_analysis_outputs"


def default_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def make_run_output_dir(run_id: str | None = None) -> Path:
    run_id = run_id or default_run_id()
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    run_dir = OUTPUT_ROOT / run_id
    if run_dir.exists():
        raise FileExistsError(f"Output run directory already exists: {run_dir}. Use a new --run-id.")
    run_dir.mkdir(parents=True)
    return run_dir


def output_path(run_dir: Path, *parts: str) -> Path:
    path = run_dir.joinpath(*parts)
    resolved_run = run_dir.resolve()
    resolved_parent = path.parent.resolve()
    if resolved_run != resolved_parent and resolved_run not in resolved_parent.parents:
        raise ValueError(f"Output path escapes run directory: {path}")
    return path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_line_number"] = line_number
            rows.append(row)
    return rows


def read_jsonl_zip(path: Path) -> list[dict]:
    rows = []
    with zipfile.ZipFile(path) as archive:
        for member in sorted(name for name in archive.namelist() if name.endswith(".jsonl")):
            text = archive.read(member).decode("utf-8")
            for line_number, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_zip_member"] = member
                row["_line_number"] = line_number
                rows.append(row)
    return rows


def zip_jsonl_inventory(path: Path) -> list[dict]:
    inventory = []
    with zipfile.ZipFile(path) as archive:
        for member in sorted(name for name in archive.namelist() if name.endswith(".jsonl")):
            row_count = sum(1 for line in archive.read(member).decode("utf-8").splitlines() if line.strip())
            inventory.append({"member": member, "row_count": row_count})
    return inventory


def write_csv(path: Path, rows: Iterable[dict] | pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(path, index=False)
        return
    materialized = list(rows)
    if not materialized:
        pd.DataFrame().to_csv(path, index=False)
        return
    columns = sorted({key for row in materialized for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(materialized)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
