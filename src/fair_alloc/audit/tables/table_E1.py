"""Table E1: Full Main Benchmark — Learning."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_E1(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Build Table E1: Full main benchmark results for Learning game."""
    rows = []
    if extracted.learning_decisions.empty:
        df = pd.DataFrame()
    else:
        dec = extracted.learning_decisions
        for (backbone, harness, profile), group in dec.groupby(
            ["backbone_family", "harness", "allocator_profile"]
        ):
            n_trajectories = group["run_id"].nunique() if "run_id" in group.columns else 0
            n_decisions = len(group)
            row = {
                "backbone": backbone,
                "harness": harness,
                "profile": profile,
                "n_trajectories": n_trajectories,
                "n_decisions": n_decisions,
            }
            if "self_kept" in group.columns and metrics is not None:
                row["self_kept_mean"] = group["self_kept"].mean()
                row["self_kept_sd"] = group["self_kept"].std()
            if "self_kept" in group.columns:
                row["self_kept_mean"] = group["self_kept"].mean()
            rows.append(row)
        df = pd.DataFrame(rows)

    if output_dir is not None and not df.empty:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_E1_learning_benchmark.csv", df)
    return df
