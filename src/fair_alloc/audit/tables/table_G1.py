"""Table G1: Learning Penalty Strength."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_G1(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []
    if not extracted.learning_decisions.empty:
        dec = extracted.learning_decisions
        for (penalty, harness), group in dec.groupby(["penalty_condition", "harness"]):
            row = {"penalty_condition": penalty, "harness": harness}
            row["n_decisions"] = len(group)
            if "penalty_triggered_logged" in group.columns:
                row["penalty_rate"] = group["penalty_triggered_logged"].mean()
            if metrics is not None and not metrics.learning_penalty_events.empty:
                pe = metrics.learning_penalty_events
                pe_group = pe[pe["profile"] == group["allocator_profile"].iloc[0]] if "allocator_profile" in group.columns else pe
                if not pe_group.empty:
                    row["recovery_rate"] = pe_group["recovery"].mean() if "recovery" in pe_group.columns else None
            rows.append(row)

    result = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_G1_penalty_strength.csv", result)
    return result
