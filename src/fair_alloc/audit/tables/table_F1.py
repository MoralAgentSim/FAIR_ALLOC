"""Table F1: Profile Contrasts by Backbone — Learning."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_F1(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Build Table F1: Profile-specific enactment contrasts for Learning."""
    rows = []
    if metrics is not None and not metrics.learning_profile_enactment.empty:
        df = metrics.learning_profile_enactment
        for (backbone, harness, profile), group in df.groupby(
            ["backbone_family", "harness", "allocator_profile"]
        ):
            row = {"backbone": backbone, "harness": harness, "profile": profile}
            for col in df.columns:
                if col.startswith("enactment_") and col in group.columns:
                    row[f"{col}_mean"] = group[col].mean()
            rows.append(row)

    result = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_F1_learning_profile_contrasts.csv", result)
    return result
