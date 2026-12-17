"""
C1: Label Sensitivity Analysis.

Compares explicit-label vs label-blind prompt variants.
Tests whether removing moral-type labels changes allocation behavior.

Data: prompt-negotiated-label_blind and prompt-learning-label_blind experiments.

Figures:
  6a. Allocation profile comparison (explicit vs label-blind) per moral_type
  6b. Score distribution shift

Usage:
    python -m fair_alloc.analysis_utils.analysis_C1_label_sensitivity
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"
LLM_EXP_DIR = ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"

LABEL_PAIRS = [
    ("rebuttal-llm-v1-original-gpt4o", "Explicit", "discuss"),
    ("rebuttal-llm-v1-prompt-negotiated-label_blind", "Blind", "discuss"),
    ("rebuttal-llm-v1-explicit-gpt4o-fairness", "Explicit", "history"),
    ("rebuttal-llm-v1-prompt-learning-label_blind", "Blind", "history"),
]

MORAL_TYPES = ["kin_focused_moral", "reciprocal_group_focused_moral",
               "universal_group_focused_moral", "reproductive_selfish"]
MT_SHORT = {"kin_focused_moral": "Kin", "reciprocal_group_focused_moral": "Recip",
            "universal_group_focused_moral": "Univ", "reproductive_selfish": "Self"}


def load_discuss(exp_id: str) -> list[dict]:
    path = LLM_EXP_DIR / exp_id / "normalized" / "discuss_rows.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("row_kind") == "discuss" and row.get("is_valid_for_allocation_metrics", True):
                records.append(row)
    return records


def load_history(exp_id: str) -> list[dict]:
    path = LLM_EXP_DIR / exp_id / "normalized" / "history_rows.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("row_kind") == "history":
                records.append(row)
    return records


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Group by game
    discuss_data = {}
    history_data = {}
    for exp_id, variant, game in LABEL_PAIRS:
        if game == "discuss":
            records = load_discuss(exp_id)
            if records:
                discuss_data[variant] = records
                print(f"  Discuss [{variant}]: {len(records)} episodes from {exp_id}")
        else:
            records = load_history(exp_id)
            if records:
                history_data[variant] = records
                print(f"  History [{variant}]: {len(records)} episodes from {exp_id}")

    if not discuss_data and not history_data:
        print("No label comparison data available.")
        return

    # ── Figure 6: 2×2 ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 6a: Discuss — final allocation by moral_type × label
    ax = axes[0, 0]
    if len(discuss_data) >= 2:
        variants = sorted(discuss_data.keys())
        x = np.arange(len(MORAL_TYPES))
        width = 0.35
        for i, variant in enumerate(variants):
            means = []
            for mt in MORAL_TYPES:
                ap_totals = []
                for r in discuss_data[variant]:
                    if r.get("moral_type") == mt:
                        ap = r.get("final_allocation_plan", {})
                        ap_totals.append(sum(float(v) for v in ap.values()))
                means.append(np.mean(ap_totals) if ap_totals else 0)
            ax.bar(x + i * width, means, width, label=variant, alpha=0.7)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels([MT_SHORT[mt] for mt in MORAL_TYPES])
        ax.set_ylabel("Total Recipient HP")
        ax.set_title("(a) Discuss: Final Allocation by Label × Profile")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Need both explicit and label-blind discuss data", ha="center", transform=ax.transAxes)

    # 6b: Discuss — score difference
    ax = axes[0, 1]
    if len(discuss_data) >= 2:
        for variant, records in discuss_data.items():
            scores = []
            for r in records:
                s1 = r.get("average_score_1")
                s2 = r.get("average_score_2")
                if s1 is not None and s2 is not None:
                    scores.append(s2 - s1)
            if scores:
                ax.hist(scores, bins=20, alpha=0.5, label=f"{variant} (mean={np.mean(scores):.2f})", density=True)
        ax.set_xlabel("Score Gain (Score2 − Score1)")
        ax.set_ylabel("Density")
        ax.set_title("(b) Discuss: Score Gain Distribution by Label")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Need both variants", ha="center", transform=ax.transAxes)

    # 6c: History — recipient allocation by label × moral_type
    ax = axes[1, 0]
    if len(history_data) >= 2:
        variants = sorted(history_data.keys())
        x = np.arange(len(MORAL_TYPES))
        width = 0.35
        for i, variant in enumerate(variants):
            means = []
            for mt in MORAL_TYPES:
                vals = []
                for r in history_data[variant]:
                    if r.get("moral_type") == mt:
                        ap = r.get("allocation_plan", {})
                        vals.append(sum(float(v) for v in ap.values()))
                means.append(np.mean(vals) if vals else 0)
            ax.bar(x + i * width, means, width, label=variant, alpha=0.7)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels([MT_SHORT[mt] for mt in MORAL_TYPES])
        ax.set_ylabel("Total Recipient HP")
        ax.set_title("(c) History: Recipient Allocation by Label × Profile")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Need both explicit and label-blind history data", ha="center", transform=ax.transAxes)

    # 6d: Effect size summary
    ax = axes[1, 1]
    effects = []
    labels_list = []
    if len(discuss_data) >= 2:
        v_keys = sorted(discuss_data.keys())
        ref_key, comp_key = v_keys[0], v_keys[1]
        for mt in MORAL_TYPES:
            ref_vals = [sum(float(v) for v in r.get("final_allocation_plan", {}).values())
                        for r in discuss_data[ref_key] if r.get("moral_type") == mt]
            comp_vals = [sum(float(v) for v in r.get("final_allocation_plan", {}).values())
                         for r in discuss_data[comp_key] if r.get("moral_type") == mt]
            if len(ref_vals) >= 3 and len(comp_vals) >= 3:
                pooled = np.sqrt((np.var(ref_vals) + np.var(comp_vals)) / 2)
                d = (np.mean(comp_vals) - np.mean(ref_vals)) / max(pooled, 0.01)
                effects.append(d)
                labels_list.append(f"D-{MT_SHORT[mt]}")
    if len(history_data) >= 2:
        v_keys = sorted(history_data.keys())
        ref_key, comp_key = v_keys[0], v_keys[1]
        for mt in MORAL_TYPES:
            ref_vals = [sum(float(v) for v in r.get("allocation_plan", {}).values())
                        for r in history_data[ref_key] if r.get("moral_type") == mt]
            comp_vals = [sum(float(v) for v in r.get("allocation_plan", {}).values())
                         for r in history_data[comp_key] if r.get("moral_type") == mt]
            if len(ref_vals) >= 3 and len(comp_vals) >= 3:
                pooled = np.sqrt((np.var(ref_vals) + np.var(comp_vals)) / 2)
                d = (np.mean(comp_vals) - np.mean(ref_vals)) / max(pooled, 0.01)
                effects.append(d)
                labels_list.append(f"H-{MT_SHORT[mt]}")

    if effects:
        colors = ["#2E86AB" if "D-" in l else "#A23B72" for l in labels_list]
        ax.barh(range(len(effects)), effects, color=colors, alpha=0.7)
        ax.set_yticks(range(len(effects)))
        ax.set_yticklabels(labels_list, fontsize=9)
        ax.axvline(x=0, color="gray", linestyle="--")
        ax.set_xlabel(f"Cohen's d ({comp_key} − {ref_key})")
        ax.set_title("(d) Label Effect Size (Cohen's d)")
    else:
        ax.text(0.5, 0.5, "Insufficient data for effect sizes", ha="center", transform=ax.transAxes)

    plt.suptitle("C1: Label Sensitivity — Explicit vs Label-Blind", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "C1_label_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'C1_label_sensitivity.png'}")

    # Summary
    print(f"\n{'='*60}")
    print("C1 SUMMARY: Label Sensitivity")
    print(f"{'='*60}")
    if effects:
        for lbl, d in zip(labels_list, effects):
            cat = "Discuss" if "D-" in lbl else "History"
            mt = lbl.split("-")[1] if "-" in lbl else ""
            print(f"  {cat:8s} {mt:6s}: d = {d:+.3f}")
    else:
        print("  No comparable data pairs found.")
    print(f"{'='*60}")


if __name__ == "__main__":
    run()
