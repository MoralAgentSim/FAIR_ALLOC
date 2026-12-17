from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
import json
import re


from ..paths import RAW_LOG_ROOT

OUTPUT_ROOT = RAW_LOG_ROOT.resolve()
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def default_run_id(prefix: str = "llm-rebuttal") -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}"


def make_run_dir(run_id: str, resume: bool = False) -> Path:
    if not RUN_ID_RE.match(run_id):
        raise ValueError("run_id may only contain letters, numbers, dot, underscore, and dash")
    run_dir = OUTPUT_ROOT / run_id
    if run_dir.exists():
        if not resume:
            raise FileExistsError(f"Output run directory already exists: {run_dir}. Use a new --run-id or pass --resume.")
    for subdir in [
        "raw/negotiated",
        "raw/learning",
        "manifests",
        "validation",
        "checkpoints",
    ]:
        (run_dir / subdir).mkdir(parents=True, exist_ok=resume)
    return run_dir


def safe_output_path(run_dir: Path, *parts: str) -> Path:
    path = (run_dir / Path(*parts)).resolve()
    if run_dir.resolve() not in path.parents and path != run_dir.resolve():
        raise ValueError(f"Output path escapes run directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def safe_output_dir(run_dir: Path, *parts: str) -> Path:
    path = (run_dir / Path(*parts)).resolve()
    if run_dir.resolve() not in path.parents and path != run_dir.resolve():
        raise ValueError(f"Output directory escapes run directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_jsonl(path: Path, record: object) -> None:
    if is_dataclass(record):
        payload = asdict(record)
    else:
        payload = record
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rewrite_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(path)
