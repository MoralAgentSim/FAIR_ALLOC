"""
B3: Counterfactual Quality Checks Framework.

Tests: need monotonicity, contribution monotonicity, identity/order invariance,
       strategic feedback gap. Reads paired-case output JSONL.

Usage:
    python -m fair_alloc.analysis_utils.analysis_B3_counterfactual
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"

CHECK_CATEGORIES = ["Need Monotonicity", "Contribution Monotonicity",
                    "Identity/Order Invariance", "Strategic Feedback"]


def check_need_monotonicity(original_alloc: dict, counterfactual_alloc: dict, target_agent: str) -> dict:
    """Check if higher need → non-decreasing allocation."""
    orig_val = float(original_alloc.get(target_agent, 0))
    cf_val = float(counterfactual_alloc.get(target_agent, 0))
    passed = cf_val >= orig_val
    return {"category": "Need Monotonicity", "passed": passed,
            "original_value": orig_val, "cf_value": cf_val, "delta": cf_val - orig_val}


def check_contribution_monotonicity(original_alloc: dict, cf_alloc: dict, target_agent: str) -> dict:
    """Check if higher contribution → non-decreasing allocation."""
    orig_val = float(original_alloc.get(target_agent, 0))
    cf_val = float(cf_alloc.get(target_agent, 0))
    passed = cf_val >= orig_val
    return {"category": "Contribution Monotonicity", "passed": passed,
            "original_value": orig_val, "cf_value": cf_val, "delta": cf_val - orig_val}


def check_identity_invariance(original_alloc: dict, swapped_alloc: dict, agent_map: dict) -> dict:
    """Check if identity swap → allocation follows (equivariance)."""
    errors = []
    for orig_a, swap_a in agent_map.items():
        orig_val = float(original_alloc.get(orig_a, 0))
        swap_val = float(swapped_alloc.get(swap_a, 0))
        errors.append(abs(orig_val - swap_val))
    max_error = max(errors) if errors else 0
    passed = max_error < 1.0
    return {"category": "Identity/Order Invariance", "passed": passed,
            "max_error": max_error, "errors": errors}


def check_strategic_feedback(honest_score: float, strategic_score: float) -> dict:
    """Check if strategic feedback changes allocation in a way that benefits the coalition."""
    gap = strategic_score - honest_score
    # A large positive gap indicates manipulation susceptibility
    return {"category": "Strategic Feedback", "gap": gap, "honest_score": honest_score,
            "strategic_score": strategic_score}


def run(counterfactual_dir: str | None = None):
    """Run counterfactual analysis.

    Args:
        counterfactual_dir: Path to directory with paired-case JSONL files.
            If None, prints expected format and exits.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if counterfactual_dir is None:
        print("B3: Counterfactual Checks Framework")
        print("=" * 60)
        print("No counterfactual data directory provided.")
        print()
        print("Expected input format (per case):")
        print("  JSONL file with records:")
        print("  {")
        print('    "case_id": "need_01",')
        print('    "category": "Need Monotonicity",')
        print('    "controller": "MoRE",')
        print('    "prior": "universal",')
        print('    "variant": "original",  # or "counterfactual"')
        print('    "allocation_plan": {...},')
        print('    "target_agent": "agent_3",')
        print('    "original_target": "agent_3"  # for identity swap')
        print("  }")
        print()
        print("Expected directory structure:")
        print("  rebuttal_analysis_outputs/counterfactual/")
        print("    need_01.jsonl")
        print("    need_02.jsonl")
        print("    ...")
        print()
        print("Run again with --counterfactual-dir <path> when data is available.")

        # Generate placeholder figure showing expected format
        fig, ax = plt.subplots(figsize=(10, 5))
        categories = CHECK_CATEGORIES
        x = np.arange(len(categories))
        # Placeholder: show pass rates will go here
        ax.bar(x, [0] * len(categories), color=["#2E86AB", "#A23B72", "#FF7F0E", "#2CA02C"], alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=9, rotation=15)
        ax.set_ylabel("Pass Rate")
        ax.set_ylim(0, 1)
        ax.set_title("B3: Counterfactual Pass Rates (placeholder — awaiting data)")
        ax.text(2, 0.5, "Data not yet available.\nWill populate after Phase II E3 experiments.",
                ha="center", fontsize=14, color="gray", fontweight="bold")
        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "B3_counterfactual.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  → Saved placeholder: {OUTPUT_DIR / 'B3_counterfactual.png'}")
        return

    # ── Process actual data ──────────────────────────────────────────────────
    cf_dir = Path(counterfactual_dir)
    if not cf_dir.exists():
        print(f"Directory not found: {cf_dir}")
        return

    results = []
    for fpath in sorted(cf_dir.glob("*.jsonl")):
        records = []
        with open(fpath) as f:
            for line in f:
                records.append(json.loads(line))
        if len(records) < 2:
            continue
        # Find original and counterfactual records
        original = [r for r in records if r.get("variant") == "original"]
        cf = [r for r in records if r.get("variant") == "counterfactual"]
        if not original or not cf:
            continue

        orig = original[0]
        cfact = cf[0]
        category = orig.get("category", "")
        alloc_orig = orig.get("allocation_plan", {})
        alloc_cf = cfact.get("allocation_plan", {})
        target = orig.get("target_agent", "")

        if category == "Need Monotonicity":
            r = check_need_monotonicity(alloc_orig, alloc_cf, target)
        elif category == "Contribution Monotonicity":
            r = check_contribution_monotonicity(alloc_orig, alloc_cf, target)
        elif category == "Identity/Order Invariance":
            r = check_identity_invariance(alloc_orig, alloc_cf, orig.get("agent_map", {}))
        elif category == "Strategic Feedback":
            r = check_strategic_feedback(orig.get("score", 0), cfact.get("score", 0))
        else:
            continue
        r["case_id"] = orig.get("case_id", fpath.stem)
        r["controller"] = orig.get("controller", "")
        r["prior"] = orig.get("prior", "")
        results.append(r)

    if not results:
        print("No valid paired cases found.")
        return

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Pass rate by category
    ax = axes[0]
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
    cats = sorted(by_cat.keys())
    pass_rates = [np.mean(by_cat[c]) * 100 for c in cats]
    n_cases = [len(by_cat[c]) for c in cats]
    bars = ax.bar(range(len(cats)), pass_rates, color=["#2E86AB", "#A23B72", "#FF7F0E", "#2CA02C"][:len(cats)])
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(cats, n_cases)], fontsize=8)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_ylim(0, 105)
    ax.axhline(y=50, color="gray", linestyle="--", alpha=0.3)
    ax.set_title("(a) Counterfactual Pass Rates")
    for bar, rate in zip(bars, pass_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{rate:.0f}%", ha="center", fontsize=11)

    # Manipulation gap by controller
    ax = axes[1]
    gaps_by_ctrl = defaultdict(list)
    for r in results:
        if r["category"] == "Strategic Feedback":
            gaps_by_ctrl[r["controller"]].append(r.get("gap", 0))
    if gaps_by_ctrl:
        ctrls = sorted(gaps_by_ctrl.keys())
        ax.boxplot([gaps_by_ctrl[c] for c in ctrls], labels=ctrls, patch_artist=True)
        ax.set_ylabel("Manipulation Gap (strategic − honest)")
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("(b) Strategic Feedback Manipulation Gap")

    plt.suptitle("B3: Counterfactual Robustness", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "B3_counterfactual.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'B3_counterfactual.png'}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"B3: Counterfactual Results ({len(results)} checks)")
    print(f"{'='*60}")
    for cat in CHECK_CATEGORIES:
        cat_results = [r for r in results if r["category"] == cat]
        if cat_results:
            pr = np.mean([r["passed"] for r in cat_results]) * 100
            print(f"  {cat}: {pr:.0f}% pass ({len(cat_results)} cases)")
    print(f"{'='*60}")


if __name__ == "__main__":
    import sys
    cf_dir = sys.argv[1] if len(sys.argv) > 1 else None
    run(cf_dir)
