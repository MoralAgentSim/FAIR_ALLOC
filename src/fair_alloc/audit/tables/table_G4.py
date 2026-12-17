"""Table G4: Receiver Composition (Hybrid Receivers)."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_G4(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []
    if not extracted.negotiation_episodes.empty:
        ep = extracted.negotiation_episodes
        for (receiver_comp, harness, profile), group in ep.groupby(
            ["receiver_composition", "harness", "allocator_profile"]
        ):
            rows.append({
                "receiver_composition": receiver_comp,
                "harness": harness,
                "allocator_profile": profile,
                "n_episodes": len(group),
            })
    result = pd.DataFrame(rows)
    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_G4_receiver_composition.csv", result)
    return result
