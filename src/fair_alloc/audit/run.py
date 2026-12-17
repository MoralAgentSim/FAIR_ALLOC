"""
Single entry point for the Fairness Agent analysis pipeline.

Usage:
    conda run -n morality_ai python -m analysis.run \\
        --out results/fairness_audit --stage all

    conda run -n morality_ai python -m analysis.run \\
        --out results/fairness_audit --stage extract

    conda run -n morality_ai python -m analysis.run \\
        --out results/fairness_audit --stage figures
"""

from __future__ import annotations

import argparse
import pandas as pd
import json
import time
from datetime import datetime
from pathlib import Path

from .config import OUTPUT_ROOT, SEED
from .discover import all_experiments, build_inventory_summary
from .extract import run_extraction
from .validate import run_validation
from .audit import run_audit
from .metrics import run_metrics
from .profile_metrics import run_profile_metrics
from .stats import run_statistics
from .summary_tables import build_all_summary_tables
from .schema import ExtractedBundle, MetricsBundle, StatsBundle
from fair_alloc.analysis_utils.io_utils import write_csv, write_text


def _ensure_output_dir(path_str: str) -> Path:
    path = Path(path_str)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_inventory(output_dir: Path) -> None:
    """Save experiment inventory to output/00_inventory/."""
    inv_dir = output_dir / "00_inventory"
    inv_dir.mkdir(parents=True, exist_ok=True)

    inventory = build_inventory_summary()
    write_csv(inv_dir / "experiment_inventory.csv", inventory)

    # Also write as JSON for machine reading
    write_text(inv_dir / "experiment_inventory.json", json.dumps(inventory, indent=2, ensure_ascii=False))

    # Repository metadata
    metadata = {
        "analysis_time": datetime.now().isoformat(),
        "seed": SEED,
        "random_seed_note": "Fixed seed for reproducibility",
    }
    write_text(inv_dir / "analysis_metadata.json", json.dumps(metadata, indent=2))

    print(f"  Inventory saved to {inv_dir}")


def run_pipeline(output_dir: Path, stages: list[str], strict: bool = False) -> None:
    """Run specified pipeline stages in order."""
    bundle = ExtractedBundle()
    metrics = MetricsBundle()
    stats = StatsBundle()

    # Phase 0-1: Inventory
    if "inventory" in stages or "all" in stages:
        print("\n=== Phase 0-1: Repository Inventory ===")
        _save_inventory(output_dir)
        experiments = all_experiments()
        print(f"  Found {len(experiments)} experiment sources")
        for exp in experiments:
            status = "⛔" if exp.status != "valid" else "✅"
            print(f"  {status} {exp.experiment_id:<40} {exp.backbone_family:>8} / {exp.harness:>10}")

    # Phase 4: Extraction
    if "extract" in stages or "all" in stages:
        print("\n=== Phase 4: Canonical Extraction ===")
        bundle = run_extraction(experiments=all_experiments(), output_dir=output_dir)
        print(f"  Learning decisions: {len(bundle.learning_decisions)}")
        print(f"  Learning receiver scores: {len(bundle.learning_receiver_scores)}")
        print(f"  Negotiation episodes: {len(bundle.negotiation_episodes)}")
        print(f"  Negotiation allocations: {len(bundle.negotiation_allocations)}")
        print(f"  Negotiation scores: {len(bundle.negotiation_scores)}")
        print(f"  Runs: {len(bundle.runs)}")

    # Phase 3: Audit
    if "audit" in stages or "all" in stages:
        print("\n=== Phase 3: Data Audit ===")
        run_audit(output_dir)

    # Phase 5: Validation
    if "validate" in stages or "all" in stages:
        print("\n=== Phase 5: Data Integrity Validation ===")
        issues = run_validation(bundle, output_dir=output_dir)
        if not issues.empty:
            summary = issues["issue"].value_counts().to_dict() if "issue" in issues.columns else {}
            print(f"  Issues found: {len(issues)}")
            for issue, count in sorted(summary.items()):
                print(f"    {issue}: {count}")
        else:
            print("  No issues found")

    # Phase 6: Metrics
    if "metrics" in stages or "all" in stages:
        print("\n=== Phase 6: Game-Grounded Metrics ===")
        metrics = run_metrics(bundle, output_dir=output_dir)
        metrics = run_profile_metrics(bundle, metrics, output_dir=output_dir)
        print(f"  Learning metrics: {len(metrics.learning_metrics)}")
        print(f"  Negotiation metrics: {len(metrics.negotiation_metrics)}")
        print(f"  Learning penalty events: {len(metrics.learning_penalty_events)}")

    # Phase 7: Statistics
    if "stats" in stages or "statistics" in stages or "all" in stages:
        print("\n=== Phase 7: Statistical Estimation ===")
        stats = run_statistics(bundle, metrics, output_dir=output_dir)
        if not stats.learning_estimates.empty:
            print(f"  Learning estimates: {len(stats.learning_estimates)}")
        if not stats.negotiation_estimates.empty:
            print(f"  Negotiation estimates: {len(stats.negotiation_estimates)}")

    # Phase 7.5: Summary tables
    if "summaries" in stages or "all" in stages:
        print("\n=== Phase 7.5: Summary Tables ===")
        tables_dict = build_all_summary_tables(bundle, metrics, output_dir)
        total = sum(len(v) for v in tables_dict.values() if isinstance(v, pd.DataFrame))
        print(f"  {len(tables_dict)} tables, {total} total rows")

    # Phase 8: Tables
    if "tables" in stages or "all" in stages:
        print("\n=== Phase 8: Tables ===")
        _build_all_tables(bundle, metrics, stats, output_dir)

    # Phase 9: Figures
    if "figures" in stages or "all" in stages:
        print("\n=== Phase 9: Figures ===")
        _build_all_figures(bundle, metrics, stats, output_dir)

    print("\n✅ Pipeline complete!")


def _build_all_tables(bundle: ExtractedBundle, metrics: MetricsBundle,
                      stats: StatsBundle, output_dir: Path) -> None:
    """Build and write all tables."""
    from .tables import (
        make_table_1, make_table_2,
        make_table_E1, make_table_E2, make_table_E3,
        make_table_F1, make_table_F2, make_table_F3,
        make_table_G1, make_table_G2, make_table_G3, make_table_G4,
        make_table_H1, make_table_H2,
        make_table_I1, make_table_I2,
        make_figure_table_readiness,
    )

    table_fns = [
        ("Table 1", make_table_1),
        ("Table 2", make_table_2),
        ("Table E1", make_table_E1),
        ("Table E2", make_table_E2),
        ("Table E3", make_table_E3),
        ("Table F1", make_table_F1),
        ("Table F2", make_table_F2),
        ("Table F3", make_table_F3),
        ("Table G1", make_table_G1),
        ("Table G2", make_table_G2),
        ("Table G3", make_table_G3),
        ("Table G4", make_table_G4),
        ("Table H1", make_table_H1),
        ("Table H2", make_table_H2),
        ("Table I1", make_table_I1),
        ("Table I2", make_table_I2),
        ("Readiness", make_figure_table_readiness),
    ]

    for name, fn in table_fns:
        try:
            t0 = time.time()
            df = fn(bundle, metrics, stats, output_dir)
            elapsed = time.time() - t0
            print(f"  {name}: {len(df)} rows ({elapsed:.1f}s)")
        except Exception as e:
            print(f"  {name}: ERROR — {e}")
            import traceback; traceback.print_exc()


def _build_all_figures(bundle: ExtractedBundle, metrics: MetricsBundle,
                       stats: StatsBundle, output_dir: Path) -> None:
    """Build and write all figures."""
    from .figures import (
        make_figure_2A, make_figure_2B, make_figure_2C, make_figure_2D,
        make_figure_3A, make_figure_3B, make_figure_3C,
        make_figure_3D, make_figure_3E, make_figure_3F,
        make_figure_4A, make_figure_4B, make_figure_4C, make_figure_4D,
        make_figure_5A, make_figure_5B, make_figure_5C, make_figure_5D, make_figure_5E,
        make_figure_appendix,
    )

    figure_fns = [
        ("Figure 2A", make_figure_2A),
        ("Figure 2B", make_figure_2B),
        ("Figure 2C", make_figure_2C),
        ("Figure 2D", make_figure_2D),
        ("Figure 3A", make_figure_3A),
        ("Figure 3B", make_figure_3B),
        ("Figure 3C", make_figure_3C),
        ("Figure 3D", make_figure_3D),
        ("Figure 3E", make_figure_3E),
        ("Figure 3F", make_figure_3F),
        ("Figure 4A", make_figure_4A),
        ("Figure 4B", make_figure_4B),
        ("Figure 4C", make_figure_4C),
        ("Figure 4D", make_figure_4D),
        ("Figure 5A", make_figure_5A),
        ("Figure 5B", make_figure_5B),
        ("Figure 5C", make_figure_5C),
        ("Figure 5D", make_figure_5D),
        ("Figure 5E", make_figure_5E),
        ("Appendix", make_figure_appendix),
    ]

    for name, fn in figure_fns:
        try:
            t0 = time.time()
            path = fn(bundle, metrics, stats, output_dir)
            elapsed = time.time() - t0
            if path:
                print(f"  {name}: {path.name} ({elapsed:.1f}s)")
            else:
                print(f"  {name}: skipped ({elapsed:.1f}s)")
        except Exception as e:
            print(f"  {name}: ERROR — {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fairness Agent Analysis Pipeline")
    parser.add_argument("--out", default=str(OUTPUT_ROOT),
                        help=f"Output directory (default: {OUTPUT_ROOT})")
    parser.add_argument("--stage", default="all",
                        choices=["inventory", "extract", "audit", "validate",
                                 "metrics", "stats", "statistics",
                                 "summaries", "tables", "figures", "all"],
                        help="Pipeline stage to run")
    parser.add_argument("--strict", action="store_true",
                        help="Fail on first error")
    args = parser.parse_args()

    output_dir = _ensure_output_dir(args.out)
    stages = [args.stage] if args.stage != "all" else ["all"]

    print(f"Fairness Agent Analysis Pipeline")
    print(f"  Output: {output_dir}")
    print(f"  Stage:  {args.stage}")
    print(f"  Seed:   {SEED}")
    print(f"  Time:   {datetime.now().isoformat()}")

    run_pipeline(output_dir, stages, strict=args.strict)


if __name__ == "__main__":
    main()
