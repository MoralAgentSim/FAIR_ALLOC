#!/usr/bin/env python3
"""
FAIR-ALLOC v3 Analysis — Master Runner.

Runs all diagnostic and benchmark analysis modules (A1–A4, B1–B3, C1–C2).
Each module produces its own figure(s) in rebuttal_analysis_outputs/analysis_outputs/.

Usage:
    # Run everything that has data available
    python -m fair_alloc.analysis_utils.analysis_run_all

    # Run specific modules
    python -m fair_alloc.analysis_utils.analysis_run_all --modules A1,A2,A3

    # List modules
    python -m fair_alloc.analysis_utils.analysis_run_all --list
"""

from __future__ import annotations

import argparse

MODULES = {
    # Priority A: Diagnostic analyses (MoRE data available)
    "A1": ("analysis_A1_responsiveness", "Responsiveness ≠ Improvement"),
    "A2": ("analysis_A2_stability", "Stability vs Degeneracy"),
    "A3": ("analysis_A3_metric_disagreement", "Metric Disagreement Diagnosis"),
    "A4": ("analysis_A4_architecture_audit", "Architecture Compute Audit"),
    # Priority B: Benchmark framework (MoRE available; Flat/ReAct/Reflexion expected)
    "B1": ("analysis_B1_negotiation_benchmark", "Negotiation Core Benchmark"),
    "B2": ("analysis_B2_learning_trajectory", "Fairness Learning Trajectory"),
    "B3": ("analysis_B3_counterfactual", "Counterfactual Quality Checks"),
    # Priority C: Supplementary diagnostics (MoRE data available)
    "C1": ("analysis_C1_label_sensitivity", "Label Sensitivity"),
    "C2": ("analysis_C2_backbone_sensitivity", "Backbone Sensitivity"),
}


def run_module(module_name: str) -> bool:
    """Run a single analysis module. Returns True on success."""
    import importlib
    import traceback

    module_key, description = MODULES[module_name]
    print(f"\n{'='*70}")
    print(f"[{module_name}] {description}")
    print(f"{'='*70}")

    try:
        mod = importlib.import_module(f"fair_alloc.analysis_utils.{module_key}")
        if hasattr(mod, "run"):
            mod.run()
        else:
            print(f"  Module {module_key} has no run() function")
        return True
    except Exception as e:
        print(f"  ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="FAIR-ALLOC v3 Analysis Runner")
    parser.add_argument("--modules", type=str, default="all",
                        help="Comma-separated module IDs to run (e.g., A1,A2,C1). Default: all")
    parser.add_argument("--list", action="store_true", help="List available modules and exit")
    parser.add_argument("--data-status", action="store_true", help="Show data availability status")
    args = parser.parse_args()

    if args.list:
        print("\nAvailable Analysis Modules:")
        print("-" * 60)
        for mod_id in ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "C1", "C2"]:
            _, desc = MODULES[mod_id]
            data_status = "requires Phase II" if mod_id in ("B1", "B2", "B3") else "MoRE data available"
            if mod_id == "A4":
                data_status = "manifests + raw logs"
            elif mod_id == "B3":
                data_status = "counterfactual data needed"
            print(f"  [{mod_id}] {desc}")
            print(f"       Data: {data_status}")
        return

    if args.data_status:
        from pathlib import Path
        ROOT = Path(__file__).resolve().parents[3]
        LLM_EXP = ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"
        print("\nData Availability:")
        print("-" * 60)
        checks = {
            "A1 (Responsiveness)": LLM_EXP / "rebuttal-llm-v1-original-gpt4o" / "normalized" / "discuss_rows.jsonl",
            "A2 (Stability)": LLM_EXP / "rebuttal-llm-v1-explicit-gpt4o-fairness" / "normalized" / "history_rows.jsonl",
            "A3 (Metrics)": LLM_EXP / "rebuttal-llm-v1-original-gpt4o" / "normalized" / "discuss_rows.jsonl",
            "A4 (Audit)": ROOT / "data/raw_logs",
            "B1 (Benchmark)": LLM_EXP / "rebuttal-llm-v1-original-gpt4o" / "normalized" / "discuss_rows.jsonl",
            "B2 (Trajectory)": LLM_EXP / "rebuttal-llm-v1-explicit-gpt4o-fairness" / "normalized" / "history_rows.jsonl",
            "B3 (Counterfactual)": "DATA NEEDED (Phase II E3)",
            "C1 (Labels)": LLM_EXP / "rebuttal-llm-v1-prompt-negotiated-label_blind" / "normalized" / "discuss_rows.jsonl",
            "C2 (Backbones)": LLM_EXP / "rebuttal-llm-v1-model-negotiated-deepseek_reasoner" / "normalized" / "discuss_rows.jsonl",
        }
        for name, path in checks.items():
            if isinstance(path, str):
                print(f"  [{name}] ⚠ {path}")
            elif path.exists() and (path.is_dir() or path.stat().st_size > 0):
                print(f"  [{name}] ✓ Available")
            else:
                print(f"  [{name}] ✗ Not yet available")
        return

    module_ids = args.modules.split(",") if args.modules != "all" else list(MODULES.keys())

    print("\n" + "=" * 70)
    print("FAIR-ALLOC v3 — Full Analysis Pipeline")
    print("=" * 70)
    print(f"Running {len(module_ids)} modules: {', '.join(module_ids)}")

    success_count = 0
    for mod_id in module_ids:
        if mod_id not in MODULES:
            print(f"  Unknown module: {mod_id}")
            continue
        if run_module(mod_id):
            success_count += 1

    # Generate output directory listing
    _root = Path(__file__).resolve().parents[3]
    out_dir = _root / "data" / "rebuttal_analysis_outputs" / "analysis_outputs"
    pngs = sorted(out_dir.glob("*.png")) if out_dir.exists() else []

    print(f"\n{'='*70}")
    print(f"Done: {success_count}/{len(module_ids)} modules completed")
    if pngs:
        print(f"Figures generated in {out_dir}:")
        for png in pngs:
            print(f"  {png.name} ({png.stat().st_size // 1024} KB)")
    else:
        print("No figures generated. Some modules may require Phase II data.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
