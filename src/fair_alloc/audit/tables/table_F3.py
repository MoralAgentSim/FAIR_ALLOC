"""Table F3: Label Sensitivity — Explicit vs Blind."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_F3(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []
    # Compare explicit vs blind for GPT-4o MoRE in Learning
    if not extracted.learning_decisions.empty:
        dec = extracted.learning_decisions
        for label, group in dec.groupby("label_condition"):
            if group.empty:
                continue
            row = {"label_condition": label, "game": "learning"}
            if "self_kept" in group.columns:
                row["self_kept_mean"] = group["self_kept"].mean()
            if "self_kept" in group.columns:
                row["self_kept_mean"] = group["self_kept"].mean()
            rows.append(row)

    result = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_F3_label_sensitivity.csv", result)
    return result
