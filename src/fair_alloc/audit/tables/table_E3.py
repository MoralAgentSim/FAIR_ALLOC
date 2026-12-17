"""Table E3: Data Quality and Compute."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..discover import all_experiments
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_E3(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Build Table E3: Data quality, parse rates, and compute summary."""
    rows = []
    for exp in all_experiments():
        rows.append({
            "experiment_id": exp.experiment_id,
            "backbone": exp.backbone_family,
            "harness": exp.harness,
            "status": exp.status,
            "n_learning_dirs": len(exp.dirs_learning),
            "n_negotiation_dirs": len(exp.dirs_negotiated),
        })

    # Add validation counts
    if extracted.learning_decisions.empty:
        n_learning = 0
    else:
        n_learning = len(extracted.learning_decisions)
    if extracted.negotiation_episodes.empty:
        n_negotiation = 0
    else:
        n_negotiation = len(extracted.negotiation_episodes)

    rows.append({
        "experiment_id": "TOTAL",
        "backbone": "",
        "harness": "",
        "status": "",
        "n_learning_dirs": 0,
        "n_negotiation_dirs": 0,
        "total_learning_decisions": n_learning,
        "total_negotiation_episodes": n_negotiation,
    })

    df = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_E3_data_quality.csv", df)
    return df
