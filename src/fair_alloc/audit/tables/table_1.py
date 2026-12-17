"""Table 1: Experimental Matrix (spec §17)."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from ..discover import all_experiments
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_1(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Build Table 1: Experimental Matrix from the hardcoded manifest + extracted data."""
    rows = []
    for exp in all_experiments():
        # Count independent units from extracted data
        n_learning = 0
        n_negotiation = 0
        if not extracted.learning_decisions.empty:
            n_learning = len(extracted.learning_decisions[
                extracted.learning_decisions["source_id"] == exp.experiment_id
            ]["run_id"].unique()) if "run_id" in extracted.learning_decisions.columns else 0
        if not extracted.negotiation_episodes.empty:
            n_negotiation = len(extracted.negotiation_episodes[
                extracted.negotiation_episodes["source_id"] == exp.experiment_id
            ])


        rows.append({
            "experiment_id": exp.experiment_id,
            "game": exp.game,
            "backbone": exp.backbone_family,
            "model": f"{exp.provider}/{exp.exact_model}",
            "harness": exp.harness,
            "moral_condition": exp.moral_condition,
            "label": exp.label_condition,
            "penalty": exp.penalty_condition,
            "reflection": exp.reflection_condition,
            "n_learning_units": n_learning,
            "n_negotiation_episodes": n_negotiation,
            "n_learning_dirs": len(exp.dirs_learning),
            "n_negotiation_dirs": len(exp.dirs_negotiated),
            "status": exp.status,
        })

    df = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "main"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_1_experimental_matrix.csv", df)

    return df
