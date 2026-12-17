"""Table F2: Profile Contrasts by Backbone — Negotiation."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_F2(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []
    if metrics is not None and not metrics.negotiation_enactment.empty:
        df = metrics.negotiation_enactment
        # Merge with episodes for backbone/harness info
        if not extracted.negotiation_episodes.empty:
            ep = extracted.negotiation_episodes.copy()
            if "episode_id" in ep.columns and "episode_id" in df.columns:
                merged = df.merge(ep[["episode_id", "backbone_family", "harness", "allocator_profile"]],
                                  on="episode_id", how="left")
                for (backbone, harness, profile), group in merged.groupby(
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
        write_csv(table_dir / "table_F2_negotiation_profile_contrasts.csv", result)
    return result
