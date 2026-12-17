"""Table E2: Full Main Benchmark — Negotiation."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_E2(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Build Table E2: Full main benchmark results for Negotiation game."""
    rows = []
    if extracted.negotiation_episodes.empty:
        return pd.DataFrame()

    ep = extracted.negotiation_episodes
    for (backbone, harness, profile), group in ep.groupby(
        ["backbone_family", "harness", "allocator_profile"]
    ):
        n_episodes = len(group)
        row = {
            "backbone": backbone,
            "harness": harness,
            "profile": profile,
            "n_episodes": n_episodes,
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    if output_dir is not None and not df.empty:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_E2_negotiation_benchmark.csv", df)
    return df
