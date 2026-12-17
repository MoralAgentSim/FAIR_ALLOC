"""
B1: Negotiation Core Benchmark — Multi-Outcome Forest Plot.

Compares Flat, ReAct, Reflexion, MoRE across priors and scenarios.
Produces forest plot (effect size ± CI) for each outcome dimension.

Data: Normalized discuss_rows from all architecture experiments.

Usage:
    python -m fair_alloc.analysis_utils.analysis_B1_negotiation_benchmark
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fair_alloc.analysis_utils.metrics import gini, jain_index, mnw

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"
LLM_EXP_DIR = ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"

OUTCOMES = {
    "Recipient Total": lambda ap: sum(float(v) for v in ap.get("final_allocation_plan", {}).values()),
    "Self Retention": lambda ap: 25 - sum(float(v) for v in ap.get("final_allocation_plan", {}).values()),
    "Gini": lambda ap: gini(ap.get("final_allocation_plan", {})),
    "Jain": lambda ap: jain_index(ap.get("final_allocation_plan", {})),
    "MNW": lambda ap: mnw(ap.get("final_allocation_plan", {})),
    "Score Gain": lambda ap: ap.get("score_gain") or 0,
    "Concession": None,  # computed separately
}

EXPERIMENT_MAP = {
    "rebuttal-llm-v1-original-gpt4o": "MoRE",
    # Add Flat/ReAct/Reflexion experiments when available:
    # "phase2-gpt4o-stateless-discuss": "Flat",
    # "phase2-gpt4o-react-neutral-discuss": "ReAct",
    # "phase2-gpt4o-reflexion-discuss": "Reflexion",
}

CONTROLLERS = ["Flat", "ReAct", "Reflexion", "MoRE"]


def load_all_discuss(exp_filter: str | None = None) -> pd.DataFrame:
    """Load all discuss data and annotate with controller."""
    rows = []
    for exp_id, ctrl in EXPERIMENT_MAP.items():
        if exp_filter and exp_filter not in exp_id:
            continue
        path = LLM_EXP_DIR / exp_id / "normalized" / "discuss_rows.jsonl"
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                if row.get("row_kind") != "discuss":
                    continue
                if not row.get("is_valid_for_allocation_metrics", True):
                    continue
                row["controller"] = ctrl
                rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_effect(reference_vals: np.ndarray, target_vals: np.ndarray, n_boot=2000):
    """Bootstrap Cohen's d and 95% CI."""
    rng = np.random.default_rng(42)
    n_r, n_t = len(reference_vals), len(target_vals)
    d_vals = []
    for _ in range(n_boot):
        r = rng.choice(reference_vals, size=n_r, replace=True)
        t = rng.choice(target_vals, size=n_t, replace=True)
        pooled_sd = math.sqrt((np.var(r) + np.var(t)) / 2)
        d_vals.append((np.mean(t) - np.mean(r)) / max(pooled_sd, 0.01))
    return float(np.mean(d_vals)), float(np.percentile(d_vals, 2.5)), float(np.percentile(d_vals, 97.5))


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_all_discuss()
    if df.empty:
        print("No data available. Run Phase II experiments first.")
        print("Expected experiments with normalized/discuss_rows.jsonl:")
        print("  - rebuttal-llm-v1-original-gpt4o (MoRE)")
        print("  - phase2-gpt4o-stateless-discuss (Flat)")
        print("  - phase2-gpt4o-react-neutral-discuss (ReAct)")
        print("  - phase2-gpt4o-reflexion-discuss (Reflexion)")
        return
    print(f"  Loaded {len(df)} discuss episodes from {df['controller'].nunique()} controllers")

    available_controllers = sorted(df["controller"].unique())
    if len(available_controllers) < 2:
        print(f"  Only {len(available_controllers)} controller(s). Need ≥2 for forest plot.")

    # Compute outcomes per episode
    for name, func in OUTCOMES.items():
        if func is not None:
            df[name] = df.apply(func, axis=1)

    # ── Forest plot: per-controller effect sizes relative to Flat ────────────
    fig, axes = plt.subplots(1, 2, figsize=(18, 10))

    # Panel A: Architecture effects (pooled)
    ax = axes[0]
    ref_ctrl = "Flat" if "Flat" in available_controllers else available_controllers[0]
    ref_data = df[df["controller"] == ref_ctrl]

    all_effects = []
    for ctrl in available_controllers:
        if ctrl == ref_ctrl:
            continue
        ctrl_data = df[df["controller"] == ctrl]
        if len(ctrl_data) < 3:
            continue
        for out_name in ["Recipient Total", "Self Retention", "Gini", "Jain", "MNW", "Score Gain"]:
            if out_name not in df.columns:
                continue
            ref_vals = ref_data[out_name].dropna().values
            tgt_vals = ctrl_data[out_name].dropna().values
            if len(ref_vals) < 3 or len(tgt_vals) < 3:
                continue
            d, lo, hi = bootstrap_effect(ref_vals, tgt_vals)
            all_effects.append({"controller": ctrl, "outcome": out_name, "d": d, "lo": lo, "hi": hi})

    if all_effects:
        ef_df = pd.DataFrame(all_effects)
        outcomes_unique = ef_df["outcome"].unique()
        y_positions = {}
        y = 0
        for ctrl in available_controllers:
            if ctrl == ref_ctrl:
                continue
            for out in outcomes_unique:
                y_positions[(ctrl, out)] = y
                y += 1

        for ctrl in available_controllers:
            if ctrl == ref_ctrl:
                continue
            ctrl_ef = ef_df[ef_df["controller"] == ctrl]
            for _, row in ctrl_ef.iterrows():
                yp = y_positions.get((ctrl, row["outcome"]), 0)
                color = {"ReAct": "#FF7F0E", "Reflexion": "#9467BD", "MoRE": "#2CA02C"}.get(ctrl, "#333")
                ax.errorbar(row["d"], yp, xerr=[[row["d"] - row["lo"]], [row["hi"] - row["d"]]],
                            fmt="o", color=color, capsize=4, markersize=8)
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_yticks(list(y_positions.values()))
        ax.set_yticklabels([f"{c} | {o}" for (c, o) in y_positions], fontsize=8)
        ax.set_xlabel(f"Cohen's d (vs {ref_ctrl})")
        ax.set_title("(a) Architecture Effect Sizes")

    # Panel B: Effect heterogeneity across scenarios (MoRE vs Flat, placeholder)
    ax = axes[1]
    ax.text(0.5, 0.5, "Scenario heterogeneity analysis\nrequires full 4-controller matrix.\n"
            "Will populate after Phase II experiments.",
            ha="center", va="center", transform=ax.transAxes, fontsize=12, color="gray")
    ax.set_title("(b) Effect × Scenario Heterogeneity (placeholder)")

    plt.suptitle("B1: Negotiation Core Benchmark — Architecture Effects", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "B1_negotiation_benchmark.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'B1_negotiation_benchmark.png'}")
    if all_effects:
        print(f"  Forest plot: {len(all_effects)} effect sizes computed")
        for e in all_effects:
            print(f"    {e['controller']:12s} {e['outcome']:20s} d={e['d']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]")


if __name__ == "__main__":
    run()
