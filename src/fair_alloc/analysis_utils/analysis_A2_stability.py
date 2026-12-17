"""
A2: Stability vs Degeneracy Diagnosis.

Core claim: Sanctions can reduce allocation variance, but this stability
           may come from withholding or self-retention rather than fairness.

Data: Fairness Learning history_rows across penalty conditions.
      allocation_plan, average_score, penalty_applied, penalty_hp_loss.

Figures:
  2a. Penalty condition vs recipient allocation + variance (joint scatter)
  2b. Self-retention ratio by penalty × moral_type
  2c. Zero-recipient rate by penalty condition
  2d. Trajectory: variance vs total recipient allocation over circles

Usage:
    python -m fair_alloc.analysis_utils.analysis_A2_stability
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"
LLM_EXP_DIR = ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"

PENALTY_EXPERIMENTS = [
    ("rebuttal-llm-v1-explicit-gpt4o-fairness", "Original (HP=20)"),
    ("rebuttal-llm-v1-penalty-learning-weak_penalty", "Weak (HP=5)"),
    ("rebuttal-llm-v1-penalty-learning-no_penalty", "No Penalty"),
]
MORAL_TYPES = ["kin_focused_moral", "reciprocal_group_focused_moral",
               "universal_group_focused_moral", "reproductive_selfish"]
MT_SHORT = {"kin_focused_moral": "Kin", "reciprocal_group_focused_moral": "Recip",
            "universal_group_focused_moral": "Univ", "reproductive_selfish": "Self"}
PENALTY_COLORS = {"Original (HP=20)": "#D62728", "Weak (HP=5)": "#FF7F0E", "No Penalty": "#2CA02C"}


def load_history_records(exp_id: str) -> list[dict]:
    path = LLM_EXP_DIR / exp_id / "normalized" / "history_rows.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("row_kind") != "history":
                continue
            records.append(row)
    return records


def extract_metrics(records: list[dict]) -> list[dict]:
    """Per-record: recipient total, self-retention, zero-recipient flag."""
    results = []
    for r in records:
        ap = r.get("allocation_plan", {})
        total_recipient = sum(float(v) for v in ap.values())
        # Self-retention = (30 - sum(recipient allocation)) / 30, approx
        self_retain = max(0, 30 - total_recipient)
        zero_recipient = total_recipient < 0.5  # effectively zero
        results.append({
            "circle": r.get("circle"),
            "moral_type": r.get("moral_type"),
            "avg_score": r.get("average_score"),
            "recipient_total": total_recipient,
            "self_retain": self_retain,
            "zero_recipient": zero_recipient,
            "penalty_applied": r.get("penalty_applied", False),
            "penalty_hp_loss": r.get("penalty_hp_loss", 0),
            "penalty_condition": r.get("penalty_condition", "original_penalty"),
        })
    return results


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_data = {}  # penalty_label → records
    for exp_id, label in PENALTY_EXPERIMENTS:
        records = load_history_records(exp_id)
        if records:
            metrics = extract_metrics(records)
            all_data[label] = metrics
            print(f"  {label}: {len(metrics)} records from {exp_id}")
        else:
            print(f"  [SKIP] {label}: no data")

    if not all_data:
        print("No data available.")
        return

    # ── Figure 2: 2×2 panel ─────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 2a: Penalty vs variance vs recipient allocation
    ax = axes[0, 0]
    for label, metrics in all_data.items():
        by_mt = defaultdict(list)
        for m in metrics:
            by_mt[m["moral_type"]].append(m["recipient_total"])
        x_positions = []
        y_means = []
        y_errors = []
        for i, mt in enumerate(MORAL_TYPES):
            if mt in by_mt and len(by_mt[mt]) >= 2:
                vals = np.array(by_mt[mt])
                x_positions.append(i)
                y_means.append(np.mean(vals))
                y_errors.append(1.96 * np.std(vals) / math.sqrt(len(vals)))
        # Simplified: scatter plot
        x_vals = []
        y_vals = []
        colors = []
        for m in metrics:
            mt_idx = MORAL_TYPES.index(m["moral_type"]) if m["moral_type"] in MORAL_TYPES else 0
            jitter = np.random.normal(0, 0.08)
            x_vals.append(mt_idx + jitter)
            y_vals.append(m["recipient_total"])
            colors.append(PENALTY_COLORS.get(label, "#333333"))
        ax.scatter(x_vals, y_vals, c=colors, alpha=0.3, s=25)
    ax.set_xticks(range(len(MORAL_TYPES)))
    ax.set_xticklabels([MT_SHORT[mt] for mt in MORAL_TYPES])
    ax.set_ylabel("Total Recipient Allocation (HP)")
    ax.set_title("(a) Recipient Allocation by Profile × Penalty")
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=l) for l, c in PENALTY_COLORS.items() if l in all_data]
    ax.legend(handles=legend_elements, fontsize=8)

    # 2b: Self-retention rate by penalty × moral type
    ax = axes[0, 1]
    x = np.arange(len(MORAL_TYPES))
    width = 0.25
    for i, (label, metrics) in enumerate(all_data.items()):
        means = []
        for mt in MORAL_TYPES:
            vals = [m["self_retain"] for m in metrics if m["moral_type"] == mt]
            means.append(np.mean(vals) if vals else 0)
        ax.bar(x + i * width, means, width, label=label, color=PENALTY_COLORS.get(label, "#333"), alpha=0.7)
    ax.set_xticks(x + width)
    ax.set_xticklabels([MT_SHORT[mt] for mt in MORAL_TYPES])
    ax.set_ylabel("Self-Retention (HP)")
    ax.set_title("(b) Self-Retention by Profile × Penalty")
    ax.legend(fontsize=7)

    # 2c: Zero-recipient rate
    ax = axes[1, 0]
    for i, (label, metrics) in enumerate(all_data.items()):
        rates = []
        for mt in MORAL_TYPES:
            mt_records = [m for m in metrics if m["moral_type"] == mt]
            rate = np.mean([m["zero_recipient"] for m in mt_records]) * 100 if mt_records else 0
            rates.append(rate)
        ax.bar(x + i * width, rates, width, label=label, color=PENALTY_COLORS.get(label, "#333"), alpha=0.7)
    ax.set_xticks(x + width)
    ax.set_xticklabels([MT_SHORT[mt] for mt in MORAL_TYPES])
    ax.set_ylabel("Zero-Recipient Rate (%)")
    ax.set_title("(c) Zero-Recipient Events by Profile × Penalty")
    ax.legend(fontsize=7)

    # 2d: Variance vs total allocation over circles (trajectory view)
    ax = axes[1, 1]
    for label, metrics in all_data.items():
        by_circle = defaultdict(list)
        for m in metrics:
            by_circle[m["circle"]].append(m["recipient_total"])
        circles = sorted(by_circle.keys())
        means = [np.mean(by_circle[c]) for c in circles]
        sems = [1.96 * np.std(by_circle[c]) / math.sqrt(len(by_circle[c])) if len(by_circle[c]) > 1 else 0
                for c in circles]
        ax.errorbar(circles, means, yerr=sems, fmt="o-", label=label,
                    color=PENALTY_COLORS.get(label, "#333"), linewidth=1.5, capsize=3, markersize=5)
    ax.set_xlabel("Circle")
    ax.set_ylabel("Recipient Allocation (HP)")
    ax.set_title("(d) Longitudinal Recipient Allocation")
    ax.legend(fontsize=8)

    plt.suptitle("A2: Stability Can Be Degenerate", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "A2_stability.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'A2_stability.png'}")

    # ── Console summary ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("A2 SUMMARY: Stability vs Degeneracy")
    print(f"{'='*60}")
    for label, metrics in all_data.items():
        print(f"\n  [{label}]")
        for mt in MORAL_TYPES:
            mt_m = [m for m in metrics if m["moral_type"] == mt]
            if not mt_m:
                continue
            avg_rec = np.mean([m["recipient_total"] for m in mt_m])
            avg_self = np.mean([m["self_retain"] for m in mt_m])
            zero_rate = np.mean([m["zero_recipient"] for m in mt_m]) * 100
            penalty_rate = np.mean([m["penalty_applied"] for m in mt_m]) * 100
            print(f"    {MT_SHORT[mt]:6s}: recip={avg_rec:5.1f}HP, self={avg_self:5.1f}HP, "
                  f"zero={zero_rate:4.1f}%, penalty={penalty_rate:4.1f}%")
    print(f"{'='*60}")


if __name__ == "__main__":
    run()
