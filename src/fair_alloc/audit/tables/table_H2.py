"""Table H2: Human Model Coefficients."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_H2(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Table H2: Human rating model coefficients (BLOCKED without human data)."""
    df = pd.DataFrame([{"status": "BLOCKED", "note": "Human data integration not yet available"}])

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_H2_human_model_coefficients.csv", df)
    return df
