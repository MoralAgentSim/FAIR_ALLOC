"""Table G2: Learning Reflection Ablation."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_G2(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []
    if not extracted.learning_decisions.empty:
        dec = extracted.learning_decisions
        for (reflection, harness), group in dec.groupby(["reflection_condition", "harness"]):
            row = {"reflection_condition": reflection, "harness": harness}
            row["n_decisions"] = len(group)
            if "self_kept" in group.columns:
                row["self_kept_mean"] = group["self_kept"].mean()
            rows.append(row)

    result = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_G2_learning_reflection.csv", result)
    return result
