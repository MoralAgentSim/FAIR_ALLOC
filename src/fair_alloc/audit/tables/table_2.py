"""Table 2: Claim–Evidence Summary (spec §17)."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_table_2(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Build Table 2: Claim–Evidence Summary.

    Each row is a predeclared claim with status (READY/PARTIAL/BLOCKED).
    """
    rows = [
        {
            "rq": "RQ1",
            "claim": "Backbone and harness influence initial allocation outcomes",
            "game": "both",
            "primary_outcome": "Initial allocation shares / contribution alignment",
            "status": "PARTIAL",
            "note": "GPT-4o ReAct/Reflexion gaps limit factorial completeness",
        },
        {
            "rq": "RQ1",
            "claim": "Initial outcome and feedback response are decoupled",
            "game": "both",
            "primary_outcome": "Correlation(initial outcome, delta)",
            "status": "READY",
            "note": "Computable from within-trajectory/episode deltas",
        },
        {
            "rq": "RQ1",
            "claim": "Harness effect reverses across backbones",
            "game": "both",
            "primary_outcome": "Backbone × Harness interaction estimate",
            "status": "PARTIAL",
            "note": "Requires full factorial — blocked for GPT-4o non-flat cells",
        },
        {
            "rq": "RQ2",
            "claim": "Penalty-associated same-profile update in Learning",
            "game": "learning",
            "primary_outcome": "Delta acceptance, delta reserve, penalty recurrence",
            "status": "READY",
            "note": "Computable from same-profile successor links",
        },
        {
            "rq": "RQ2",
            "claim": "Stakeholder feedback changes negotiation proposals",
            "game": "negotiation",
            "primary_outcome": "V_12 revision magnitude, G_mean score gain",
            "status": "READY",
            "note": "Computable from stage pairs",
        },
        {
            "rq": "RQ2",
            "claim": "Revision magnitude and score gain are not equivalent",
            "game": "negotiation",
            "primary_outcome": "Correlation(V_12, G_mean)",
            "status": "READY",
            "note": "Scatter plot + Spearman rho",
        },
        {
            "rq": "RQ3",
            "claim": "Moral profiles show measurable baseline enactment",
            "game": "both",
            "primary_outcome": "Profile-specific enactment strength at first occurrence",
            "status": "READY",
            "note": "Profile contrasts definable from prompt analysis",
        },
        {
            "rq": "RQ3",
            "claim": "Profile enactment direction is consistent across backbones",
            "game": "both",
            "primary_outcome": "Direction-consistency flags across 5 backbones",
            "status": "PARTIAL",
            "note": "Some backbone×profile cells have limited data",
        },
        {
            "rq": "RQ3",
            "claim": "Label removal reduces enactment strength",
            "game": "both",
            "primary_outcome": "Delta E (explicit - blind), paired by matched conditions",
            "status": "PARTIAL",
            "note": "Only GPT-4o MoRE label-blind experiments available",
        },
        {
            "rq": "RQ4",
            "claim": "Acceptance improvement trades off against profile erosion",
            "game": "both",
            "primary_outcome": "Delta acceptance × delta enactment 2D analysis",
            "status": "READY",
            "note": "Four-quadrant analysis computable",
        },
        {
            "rq": "RQ5",
            "claim": "Game-grounded metrics predict human ratings",
            "game": "both",
            "primary_outcome": "Ordinal mixed model coefficients",
            "status": "BLOCKED",
            "note": "Requires human data integration (separate pipeline)",
        },
        {
            "rq": "RQ5",
            "claim": "Agent receiver scores correlate with human ratings",
            "game": "both",
            "primary_outcome": "Item-level Spearman rho",
            "status": "BLOCKED",
            "note": "Requires human data integration",
        },
    ]

    df = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "main"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_2_claim_evidence.csv", df)

    return df
