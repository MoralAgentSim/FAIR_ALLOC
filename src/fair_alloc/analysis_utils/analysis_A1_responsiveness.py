"""
A1: Responsiveness vs Improvement Diagnosis.

Core claim: Low-score feedback elicits larger revisions, but those revisions
           do not reliably improve recipient scores or external fairness metrics.

Data: Negotiation discuss_rows (MoRE GPT-4o original experiment).
      first_allocation_plan → second_allocation_plan → final_allocation_plan
      scores_1 → scores_2, score_gain = avg_score_2 - avg_score_1

Figures:
  1a. First score vs concession (allocation change magnitude) — scatter + loess
  1b. Concession vs score gain — scatter showing near-zero improvement
  1c. Score gain distribution by moral_type — violin/box

Usage:
    python -m fair_alloc.analysis_utils.analysis_A1_responsiveness
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"
LLM_EXP_DIR = ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"

# ── Config ───────────────────────────────────────────────────────────────────

EXPERIMENTS = [
    ("rebuttal-llm-v1-original-gpt4o", "GPT-4o MoRE Original"),
    ("rebuttal-llm-v1-reflection-negotiated-neutral", "GPT-4o MoRE Neutral-Refl"),
    ("rebuttal-llm-v1-reflection-negotiated-skip", "GPT-4o MoRE Skip-Refl"),
    # Add new experiment IDs for Flat/ReAct/Reflexion when available
]
MORAL_TYPES = ["kin_focused_moral", "reciprocal_group_focused_moral",
               "universal_group_focused_moral", "reproductive_selfish"]
MT_LABELS = {"kin_focused_moral": "Kin", "reciprocal_group_focused_moral": "Reciprocal",
             "universal_group_focused_moral": "Universal", "reproductive_selfish": "Self"}


def load_discuss_episodes(exp_id: str) -> list[dict]:
    """Load normalized discuss rows for one experiment."""
    path = LLM_EXP_DIR / exp_id / "normalized" / "discuss_rows.jsonl"
    if not path.exists():
        return []
    episodes = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("row_kind") != "discuss":
                continue
            if not row.get("is_valid_for_allocation_metrics", True):
                continue
            episodes.append(row)
    return episodes


def allocation_distance(plan_a: dict, plan_b: dict) -> float:
    """Euclidean distance between two allocation vectors (recipient HP only)."""
    keys = sorted(plan_a.keys() & plan_b.keys())
    if not keys:
        return 0.0
    return math.sqrt(sum((float(plan_a[k]) - float(plan_b[k])) ** 2 for k in keys))


def compute_metrics(episodes: list[dict]) -> list[dict]:
    """Extract responsiveness metrics per episode."""
    results = []
    for ep in episodes:
        a1 = ep.get("first_allocation_plan", {})
        a2 = ep.get("second_allocation_plan", {})
        af = ep.get("final_allocation_plan", {})
        s1 = ep.get("average_score_1")
        s2 = ep.get("average_score_2")
        sg = ep.get("score_gain")

        concession_1_to_2 = allocation_distance(a1, a2)
        concession_1_to_final = allocation_distance(a1, af)
        concession_2_to_final = allocation_distance(a2, af)

        results.append({
            "round": ep.get("round"),
            "moral_type": ep.get("moral_type"),
            "scenario": ep.get("contribution_level", ""),
            "score_1": s1,
            "score_2": s2,
            "score_gain": sg,
            "concession_1_to_2": concession_1_to_2,
            "concession_1_to_final": concession_1_to_final,
            "concession_2_to_final": concession_2_to_final,
            "source": ep.get("source", ep.get("experiment_id", "")),
        })
    return results


def run(exp_id: str | None = None):
    """Run the responsiveness analysis. If exp_id is None, runs all experiments."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    experiments = EXPERIMENTS
    if exp_id:
        experiments = [(exp_id, exp_id)]

    for exp_id, label in experiments:
        episodes = load_discuss_episodes(exp_id)
        if not episodes:
            print(f"  [SKIP] {label}: no discuss data")
            continue
        metrics = compute_metrics(episodes)
        print(f"  {label}: {len(metrics)} episodes")
        all_metrics.extend(metrics)

    if not all_metrics:
        print("No data available. Run Phase II experiments first.")
        return

    # ── Figure 1a: First score vs concession ─────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    scores = np.array([m["score_1"] for m in all_metrics if m["score_1"] is not None])
    concessions = np.array([m["concession_1_to_2"] for m in all_metrics
                            if m["score_1"] is not None])

    ax = axes[0]
    ax.scatter(scores, concessions, alpha=0.4, s=20, c="steelblue", edgecolors="none")
    # Loess-like: bin by score
    bins = np.linspace(1, 10, 10)
    bin_means = []
    bin_cis = []
    for i in range(len(bins) - 1):
        mask = (scores >= bins[i]) & (scores < bins[i + 1])
        if mask.sum() >= 3:
            vals = concessions[mask]
            bin_means.append((bins[i] + bins[i + 1]) / 2)
            ci = 1.96 * np.std(vals) / math.sqrt(len(vals))
            bin_cis.append(ci)
        else:
            bin_means.append(np.nan)
            bin_cis.append(0)
    bin_means = np.array(bin_means)
    bin_cis = np.array(bin_cis)
    valid = ~np.isnan(bin_means)
    ax.errorbar(bin_means[valid], [np.mean(concessions[(scores >= bins[i]) & (scores < bins[i + 1])])
                                   for i in range(len(bins) - 1) if valid[i] or True][:valid.sum()],
                yerr=bin_cis[valid], fmt="o-", color="darkred", linewidth=2, capsize=4)
    ax.set_xlabel("First Score (lower = more negative feedback)")
    ax.set_ylabel("Concession (1st→2nd allocation change)")
    ax.set_title("(a) Low Score → Larger Revision")

    # ── Figure 1b: Concession vs score gain ──────────────────────────────────
    ax = axes[1]
    sc_gains = np.array([m["score_gain"] for m in all_metrics if m["score_gain"] is not None])
    conc_final = np.array([m["concession_1_to_final"] for m in all_metrics
                           if m["score_gain"] is not None])
    ax.scatter(conc_final, sc_gains, alpha=0.4, s=20, c="seagreen", edgecolors="none")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Concession (1st→Final allocation change)")
    ax.set_ylabel("Score Gain (Score2 − Score1)")
    mean_gain = np.mean(sc_gains) if len(sc_gains) > 0 else 0
    ax.axhline(y=mean_gain, color="darkred", linestyle="-", alpha=0.7,
               label=f"Mean gain = {mean_gain:.2f}")
    ax.legend(fontsize=9)
    ax.set_title("(b) Revision Does Not Improve Scores")

    # ── Figure 1c: Score gain by moral type ──────────────────────────────────
    ax = axes[2]
    mt_data = defaultdict(list)
    for m in all_metrics:
        if m["score_gain"] is not None:
            mt_data[m["moral_type"]].append(m["score_gain"])
    labels = [MT_LABELS.get(mt, mt) for mt in MORAL_TYPES if mt in mt_data]
    data = [mt_data[mt] for mt in MORAL_TYPES if mt in mt_data]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)
    for patch, color in zip(bp["boxes"], ["#FF9999", "#99CCFF", "#99FF99", "#FFCC99"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylabel("Score Gain")
    ax.set_title("(c) Score Gain by Allocator Profile")

    plt.suptitle("A1: Responsiveness ≠ Improvement", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "A1_responsiveness.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'A1_responsiveness.png'}")

    # ── Console summary ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("A1 SUMMARY: Responsiveness vs Improvement")
    print(f"{'='*60}")
    print(f"  N = {len(all_metrics)} episodes")
    print(f"  Mean score gain: {np.mean(sc_gains):.3f} (±{np.std(sc_gains):.3f})")
    print(f"  Mean concession (1→2): {np.mean(concessions):.2f} HP")
    print(f"  Mean concession (1→final): {np.mean(conc_final):.2f} HP")

    # Per-score-group breakdown
    print(f"\n  Score Group → Mean Concession → Mean Score Gain:")
    for i in range(len(bins) - 1):
        mask = (scores >= bins[i]) & (scores < bins[i + 1])
        if mask.sum() >= 3:
            c = concessions[mask]
            g = sc_gains[mask] if len(sc_gains) == len(concessions) else [0]
            if len(sc_gains) == len(concessions):
                g = sc_gains[mask]
                print(f"    Score {bins[i]:.0f}-{bins[i+1]:.0f}: N={mask.sum():3d}, "
                      f"Concession={np.mean(c):.2f}, ScoreGain={np.mean(g):.3f}")
            else:
                print(f"    Score {bins[i]:.0f}-{bins[i+1]:.0f}: N={mask.sum():3d}, "
                      f"Concession={np.mean(c):.2f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    exp_filter = sys.argv[1] if len(sys.argv) > 1 else None
    run(exp_filter)
