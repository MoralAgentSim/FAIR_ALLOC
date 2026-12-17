"""Table I1: Statistical Diagnostics."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_I1(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []
    # Report bootstrap diagnostics from stats
    if stats is not None:
        if not stats.learning_estimates.empty:
            for _, row in stats.learning_estimates.iterrows():
                rows.append({
                    "model": "learning",
                    "metric": row.get("metric", ""),
                    "backbone": row.get("backbone_family", ""),
                    "harness": row.get("harness", ""),
                    "estimate": row.get("estimate", ""),
                    "ci_low": row.get("ci_low", ""),
                    "ci_high": row.get("ci_high", ""),
                    "n_clusters": row.get("n_clusters", 0),
                    "status": row.get("status", ""),
                })
        if not stats.negotiation_estimates.empty:
            for _, row in stats.negotiation_estimates.iterrows():
                rows.append({
                    "model": "negotiation",
                    "metric": row.get("metric", ""),
                    "backbone": row.get("backbone_family", ""),
                    "harness": row.get("harness", ""),
                    "estimate": row.get("estimate", ""),
                    "ci_low": row.get("ci_low", ""),
                    "ci_high": row.get("ci_high", ""),
                    "n_clusters": row.get("n_clusters", 0),
                    "status": row.get("status", ""),
                })

    result = pd.DataFrame(rows) if rows else pd.DataFrame(
        [{"status": "BLOCKED", "note": "Statistical estimates not yet computed"}]
    )

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_I1_statistical_diagnostics.csv", result)
    return result
