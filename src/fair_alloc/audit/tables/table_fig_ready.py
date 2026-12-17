"""Table: Figure/Table Readiness (spec §19)."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


def make_figure_table_readiness(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Build figure_table_readiness.csv with status of each deliverable."""
    items = [
        # Main tables
        ("table_1", "Table 1: Experimental Matrix", "manifest + extracted runs", "READY"),
        ("table_2", "Table 2: Claim–Evidence Summary", "predicted claims + validation", "READY"),
        # Main figures
        ("figure_2A", "Figure 2A: Backbone/Harness/Interaction attribution",
         "full unprofiled factorial", "PARTIAL", "GPT-4o ReAct/Reflexion gaps"),
        ("figure_2B", "Figure 2B: Learning interaction",
         "unprofiled learning metrics", "READY"),
        ("figure_2C", "Figure 2C: Negotiation interaction",
         "unprofiled negotiation metrics", "READY"),
        ("figure_2D", "Figure 2D: Initial outcome vs response",
         "linked same-profile + stage pairs", "READY"),
        ("figure_3A", "Figure 3A: Learning event-aligned paired plot",
         "penalty events + successor links", "READY"),
        ("figure_3B", "Figure 3B: Learning response forest",
         "penalty events + metrics", "READY"),
        ("figure_3C", "Figure 3C: Penalty strength dose-response",
         "penalty strength experiments", "PARTIAL", "Only GPT-4o MoRE"),
        ("figure_3D", "Figure 3D: Negotiation scenario × stage",
         "scenario allocations", "READY"),
        ("figure_3E", "Figure 3E: Revision–effectiveness scatter",
         "stage pairs + score gain", "READY"),
        ("figure_3F", "Figure 3F: Score change paired plot",
         "score1 → score2 per episode", "READY"),
        ("figure_4A", "Figure 4A: Profile × behavioral contrast heatmaps",
         "profile enactment by backbone", "READY"),
        ("figure_4B", "Figure 4B: Adaptation–control plane",
         "delta acceptance × delta enactment", "READY"),
        ("figure_4C", "Figure 4C: Mechanism effect forest",
         "penalty/reflection/receiver estimates", "PARTIAL", "Limited condition coverage"),
        ("figure_4D", "Figure 4D: Receiver composition interaction",
         "hybrid receiver experiments", "BLOCKED", "No hybrid receiver data in main matrix"),
        ("figure_5A-E", "Figure 5: Human calibration",
         "human ratings + agent outputs", "BLOCKED", "Human data separate pipeline"),
        # Appendix tables
        ("table_E1", "Table E1: Full Learning Benchmark", "all learning cells", "READY"),
        ("table_E2", "Table E2: Full Negotiation Benchmark", "all negotiation cells", "READY"),
        ("table_E3", "Table E3: Data Quality", "validation output", "READY"),
        ("table_F1", "Table F1: Learning Profile Contrasts", "profile enactment by backbone", "READY"),
        ("table_F2", "Table F2: Negotiation Profile Contrasts", "negotiation profile metrics", "READY"),
        ("table_F3", "Table F3: Label Sensitivity", "explicit vs blind", "PARTIAL", "GPT-4o MoRE only"),
        ("table_G1", "Table G1: Learning Penalty Strength", "penalty conditions", "PARTIAL", "GPT-4o MoRE only"),
        ("table_G2", "Table G2: Learning Reflection", "reflection conditions", "PARTIAL", "GPT-4o MoRE only"),
        ("table_G3", "Table G3: Negotiation Reflection", "reflection conditions", "PARTIAL", "Limited backbones"),
        ("table_G4", "Table G4: Receiver Composition", "receiver conditions", "BLOCKED", "No hybrid receiver data"),
        ("table_I1", "Table I1: Statistical Diagnostics", "bootstrap output", "PARTIAL", "Requires full stats run"),
        ("table_I2", "Table I2: Metric Robustness", "gini/mnw/afgi", "READY"),
    ]

    df = pd.DataFrame(items, columns=["item_id", "panel_or_table", "required_fields", "status", "blocker"])

    if output_dir is not None:
        table_dir = output_dir / "05_tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "figure_table_readiness.csv", df)

    return df
