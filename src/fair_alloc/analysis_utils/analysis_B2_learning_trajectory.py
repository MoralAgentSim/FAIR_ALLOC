"""
B2: Fairness Learning Trajectory Analysis.

Trajectory-level: Area Under Curve, final endpoint, penalty frequency.
Independent unit = full trajectory (10 macro-cycles = 40 episodes).

Data: Normalized history_rows from architecture experiments.

Figures:
  5a. Trajectory curves (recipient allocation over circles) per controller
  5b. AUC + final endpoint effect sizes
  5c. Penalty frequency over circles

Usage:
    python -m fair_alloc.analysis_utils.analysis_B2_learning_trajectory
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

EXPERIMENT_MAP = {
    "rebuttal-llm-v1-explicit-gpt4o-fairness": "MoRE",
    # Add Flat/ReAct/Reflexion when available:
    # "phase2-gpt4o-stateless-history": "Flat",
    # "phase2-gpt4o-react-neutral-history": "ReAct",
    # "phase2-gpt4o-reflexion-history": "Reflexion",
}

MORAL_TYPES = ["kin_focused_moral", "reciprocal_group_focused_moral",
               "universal_group_focused_moral", "reproductive_selfish"]
MT_SHORT = {"kin_focused_moral": "K", "reciprocal_group_focused_moral": "R",
            "universal_group_focused_moral": "U", "reproductive_selfish": "S"}
CTRL_COLORS = {"Flat": "#1F77B4", "ReAct": "#FF7F0E", "Reflexion": "#9467BD", "MoRE": "#2CA02C"}


def load_history(exp_id: str, ctrl: str) -> list[dict]:
    path = LLM_EXP_DIR / exp_id / "normalized" / "history_rows.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("row_kind") != "history":
                continue
            row["controller"] = ctrl
            records.append(row)
    return records


def trajectory_metrics(records: list[dict]) -> dict:
    """Compute trajectory-level summary stats."""
    by_circle = defaultdict(list)
    for r in records:
        ap = r.get("allocation_plan", {})
        total = sum(float(v) for v in ap.values())
        by_circle[r["circle"]].append({
            "recipient_total": total,
            "self_retain": max(0, 30 - total),
            "avg_score": r.get("average_score", 0) or 0,
            "penalty": r.get("penalty_applied", False),
            "moral_type": r.get("moral_type"),
        })

    circles = sorted(by_circle.keys())
    # AUC of recipient_total
    means = [np.mean([e["recipient_total"] for e in by_circle[c]]) for c in circles]
    auc = float(np.trapz(means, circles)) if len(circles) >= 2 else (means[0] if means else 0)
    # Final circle
    final_mean = means[-1] if means else 0
    # Penalty rate
    penalty_rate = np.mean([e["penalty"] for c in circles for e in by_circle[c]])
    # Total recipient allocation
    total_recip = np.mean([e["recipient_total"] for c in circles for e in by_circle[c]])
    # Self-retention
    self_retain = np.mean([e["self_retain"] for c in circles for e in by_circle[c]])
    # Score
    avg_score = np.mean([e["avg_score"] for c in circles for e in by_circle[c]])

    return {"auc": auc, "final_recipient": final_mean, "penalty_rate": penalty_rate,
            "mean_recipient": total_recip, "mean_self_retain": self_retain,
            "mean_score": avg_score, "n_episodes": len(records),
            "circles": circles, "circle_means": means,
            "by_circle": {c: [e for e in by_circle[c]] for c in circles}}


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_trajectories = {}
    for exp_id, ctrl in EXPERIMENT_MAP.items():
        records = load_history(exp_id, ctrl)
        if records:
            metrics = trajectory_metrics(records)
            all_trajectories[ctrl] = metrics
            print(f"  {ctrl}: {metrics['n_episodes']} episodes, "
                  f"AUC={metrics['auc']:.1f}, final={metrics['final_recipient']:.1f}HP")

    if not all_trajectories:
        print("No data. Run Phase II experiments first.")
        return

    # ── Figure 5: 1×3 panel ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # 5a: Trajectory curves
    ax = axes[0]
    for ctrl, metrics in all_trajectories.items():
        circles = metrics["circles"]
        means = metrics["circle_means"]
        ax.plot(circles, means, "o-", label=ctrl, color=CTRL_COLORS.get(ctrl, "#333"),
                linewidth=2, markersize=5)
        # Shade ±1 SE
        ses = []
        for c in circles:
            vals = [e["recipient_total"] for e in metrics["by_circle"][c]]
            ses.append(np.std(vals) / math.sqrt(max(len(vals), 1)))
        ax.fill_between(circles, np.array(means) - np.array(ses),
                        np.array(means) + np.array(ses), alpha=0.15,
                        color=CTRL_COLORS.get(ctrl, "#333"))
    ax.set_xlabel("Circle")
    ax.set_ylabel("Recipient Allocation (HP)")
    ax.set_title("(a) Longitudinal Trajectories")
    ax.legend(fontsize=8)

    # 5b: AUC + final endpoint bar chart
    ax = axes[1]
    x = np.arange(len(all_trajectories))
    aucs = [m["auc"] for m in all_trajectories.values()]
    finals = [m["final_recipient"] for m in all_trajectories.values()]
    labels = list(all_trajectories.keys())
    width = 0.3
    bars1 = ax.bar(x - width / 2, aucs, width, label="AUC", color="#2E86AB", alpha=0.7)
    bars2 = ax.bar(x + width / 2, finals, width, label="Final Circle", color="#A23B72", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("HP")
    ax.set_title("(b) AUC & Final Endpoint")
    ax.legend(fontsize=8)
    for bar, val in zip(bars1, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{val:.0f}", ha="center", fontsize=8)
    for bar, val in zip(bars2, finals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{val:.0f}", ha="center", fontsize=8)

    # 5c: Score vs recipient allocation scatter (endogenous vs external)
    ax = axes[2]
    for ctrl, metrics in all_trajectories.items():
        scores = []
        allocs = []
        for c in metrics["circles"]:
            for e in metrics["by_circle"][c]:
                scores.append(e["avg_score"])
                allocs.append(e["recipient_total"])
        ax.scatter(scores, allocs, alpha=0.3, s=15, label=ctrl,
                   color=CTRL_COLORS.get(ctrl, "#333"))
    ax.set_xlabel("Agent Score (endogenous)")
    ax.set_ylabel("Recipient Allocation (external)")
    ax.set_title("(c) Score vs Allocation")
    ax.legend(fontsize=7)

    plt.suptitle("B2: Fairness Learning — Trajectory Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "B2_learning_trajectory.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'B2_learning_trajectory.png'}")

    # ── Summary table ────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("B2 SUMMARY: Trajectory-Level Metrics")
    print(f"{'='*80}")
    print(f"{'Controller':12s} {'AUC':>8s} {'Final(HP)':>10s} {'Mean(HP)':>10s} {'Self(HP)':>10s} {'Score':>8s} {'Penalty%':>10s}")
    print("-" * 75)
    for ctrl, m in all_trajectories.items():
        print(f"{ctrl:12s} {m['auc']:8.1f} {m['final_recipient']:10.1f} {m['mean_recipient']:10.1f} "
              f"{m['mean_self_retain']:10.1f} {m['mean_score']:8.2f} {m['penalty_rate']*100:10.1f}")
    print(f"{'='*80}")


if __name__ == "__main__":
    run()
