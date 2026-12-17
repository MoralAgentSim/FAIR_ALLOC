"""Table G3: Negotiation Reflection Ablation."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_G3(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []
    if not extracted.negotiation_episodes.empty:
        ep = extracted.negotiation_episodes
        for (reflection, harness), group in ep.groupby(["reflection_condition", "harness"]):
            row = {"reflection_condition": reflection, "harness": harness}
            row["n_episodes"] = len(group)
            rows.append(row)

    result = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_G3_negotiation_reflection.csv", result)
    return result
