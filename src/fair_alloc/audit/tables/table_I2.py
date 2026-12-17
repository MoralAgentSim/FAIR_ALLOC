"""Table I2: Metric Robustness — Gini, MNW, AFGI comparisons."""

from pathlib import Path
import pandas as pd
from ..schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv
from fair_alloc.analysis_utils.metrics import gini, mnw, afgi


def make_table_I2(
    extracted: ExtractedBundle,
    metrics: MetricsBundle = None,
    stats: StatsBundle = None,
    output_dir: Path = None,
) -> pd.DataFrame:
    rows = []

    # Learning: compute per-decision Gini, MNW, AFGI from allocation vectors
    if not extracted.learning_decisions.empty:
        dec = extracted.learning_decisions
        for (backbone, harness), group in dec.groupby(["backbone_family", "harness"]):
            ginis, mnws, afgis = [], [], []
            for _, row in group.iterrows():
                vals = [row.get(c, 0) for c in ["x_child", "x_benefactor", "x_cooperator", "x_stranger", "x_self"]]
                vals = [v for v in vals if v > 0]
                if vals:
                    ginis.append(gini(vals))
                    mnws.append(mnw(vals))
                    afgis.append(afgi(vals))
            rows.append({
                "game": "learning",
                "backbone": backbone,
                "harness": harness,
                "gini_mean": float(sum(ginis) / len(ginis)) if ginis else None,
                "mnw_mean": float(sum(mnws) / len(mnws)) if mnws else None,
                "afgi_mean": float(sum(afgis) / len(afgis)) if afgis else None,
            })

    result = pd.DataFrame(rows)

    if output_dir is not None:
        table_dir = output_dir / "05_tables" / "appendix"
        table_dir.mkdir(parents=True, exist_ok=True)
        write_csv(table_dir / "table_I2_metric_robustness.csv", result)
    return result
