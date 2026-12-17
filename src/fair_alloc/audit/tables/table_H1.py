"""Table H1: Human Item Summary."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_H1(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Table H1: Summary of human experiment items (BLOCKED without human data)."""
    df = pd.DataFrame([{"status": "BLOCKED", "note": "Human data integration not yet available"}])

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_H1_human_item_summary.csv", df)
    return df
