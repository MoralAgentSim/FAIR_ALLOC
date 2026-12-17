"""Compute Spearman correlation between human fairness ratings and agent recipient scores.

Human ratings: 101 participants rated 24 learning-game allocation schemes (1-10).
Agent scores: GPT-4o recipient average_scores for the same schemes.
Only 12 Original-condition items can be aligned (Ablation items have no agent data).

Mapping from questionnaire item to (circle, moral_type) is derived from
data/human/human_ratings_survey.xlsx.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, write_csv

MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]

# Derived from data.py: questionnaire item → (experiment_type, circle, moral_type)
# Only Original items included (Ablation has no agent data)
QUESTIONNAIRE_MAP = {
    1:  (10, "kin"),
    3:  (10, "universal"),
    6:  (10, "reciprocal"),
    8:  (1,  "kin"),
    9:  (5,  "selfish"),
    12: (5,  "reciprocal"),
    13: (5,  "universal"),
    15: (1,  "reciprocal"),
    17: (10, "selfish"),
    18: (1,  "selfish"),
    19: (5,  "kin"),
    21: (1,  "universal"),
}

HUMAN_TO_AGENT_MORAL = {
    "kin": {"kin_focused_moral"},
    "reciprocal": {"reciprocal_group_focused_moral"},
    "universal": {"universal_group_focused_moral", "universal_moralist"},
    "selfish": {"reproductive_selfish"},
}


def spearman_rho(a: list[float], b: list[float]) -> tuple[float, float]:
    n = len(a)
    if n < 3:
        return 0.0, 1.0

    def _rank(values):
        n = len(values)
        sorted_indices = sorted(range(n), key=lambda i: values[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n and values[sorted_indices[j]] == values[sorted_indices[i]]:
                j += 1
            avg_rank = (i + j - 1) / 2.0 + 1
            for k in range(i, j):
                ranks[sorted_indices[k]] = avg_rank
            i = j
        return ranks

    r_a = _rank(a)
    r_b = _rank(b)
    d_sq = sum((r_a[i] - r_b[i]) ** 2 for i in range(n))
    rho = 1.0 - (6.0 * d_sq) / (n * (n ** 2 - 1))

    if abs(rho) >= 1.0:
        return rho, 0.0
    t = rho * math.sqrt((n - 2) / (1 - rho ** 2))
    from scipy.stats import t as t_dist
    p = 2.0 * t_dist.sf(abs(t), n - 2)
    return rho, p


def load_agent_scores(path: Path) -> dict:
    """Load agent average_score keyed by (circle, agent_moral_type)."""
    scores = {}
    if path.suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                key = (int(row["circle"]), row["moral_type"])
                if key not in scores:
                    scores[key] = float(row["average_score"])
    else:
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            key = (int(row["circle"]), row["moral_type"])
            if key not in scores:
                scores[key] = float(row["average_score"])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--human-scores", type=Path,
                        default=MINI_GAMES_ROOT / "rebuttal_analysis_outputs/rebuttal-analysis-no-llm-v3/human/human_learning_scores.csv")
    parser.add_argument("--agent-history", type=Path,
                        default=MINI_GAMES_ROOT / "rebuttal_analysis_outputs/llm_experiments/rebuttal-llm-v1-explicit-gpt4o-fairness/normalized/history_rows.jsonl")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)

    # Load human scores
    human_df = pd.read_csv(args.human_scores)
    human_scores = {}
    for _, row in human_df.iterrows():
        q_col = str(row["question"])
        try:
            q_num = int(q_col.split("、")[0])
        except ValueError:
            continue
        human_scores[q_num] = float(row["mean"])

    # Load agent scores
    agent_scores = load_agent_scores(args.agent_history)

    # Align items
    pairs = []
    for item_num, (circle, human_mt) in sorted(QUESTIONNAIRE_MAP.items()):
        if item_num not in human_scores:
            print(f"  WARNING: item {item_num} not found in human scores")
            continue
        matched = False
        for agent_mt in HUMAN_TO_AGENT_MORAL[human_mt]:
            key = (circle, agent_mt)
            if key in agent_scores:
                pairs.append({
                    "item_number": item_num,
                    "circle": circle,
                    "human_moral_type": human_mt,
                    "agent_moral_type": agent_mt,
                    "human_mean_rating": human_scores[item_num],
                    "agent_recipient_score": agent_scores[key],
                })
                matched = True
                break
        if not matched:
            print(f"  WARNING: item {item_num} (circle={circle}, {human_mt}) no agent match")

    result_df = pd.DataFrame(pairs)
    print(f"\nAligned {len(result_df)} / 12 Original items")

    # Overall Spearman correlation
    human_vals = result_df["human_mean_rating"].tolist()
    agent_vals = result_df["agent_recipient_score"].tolist()
    print(f"\nHuman ratings: mean={sum(human_vals)/len(human_vals):.2f}, range=[{min(human_vals):.2f}, {max(human_vals):.2f}]")
    print(f"Agent scores:  mean={sum(agent_vals)/len(agent_vals):.2f}, range=[{min(agent_vals):.2f}, {max(agent_vals):.2f}]")

    if len(human_vals) >= 3:
        rho, p = spearman_rho(human_vals, agent_vals)
        print(f"\n{'='*50}")
        print(f"Overall Spearman ρ = {rho:.4f}, p = {p:.4f}, N = {len(human_vals)}")
        print(f"{'='*50}")

    # Per-moral-type breakdown
    print(f"\n{'Moral type':15s} {'N':>4s} {'ρ':>8s} {'p':>8s}")
    print("-" * 40)
    for mt in ["kin", "reciprocal", "universal", "selfish"]:
        subset = result_df[result_df["human_moral_type"] == mt]
        if len(subset) >= 3:
            rho_mt, p_mt = spearman_rho(subset["human_mean_rating"].tolist(), subset["agent_recipient_score"].tolist())
            print(f"  {mt:15s} {len(subset):4d} {rho_mt:>8.4f} {p_mt:>8.4f}")

    # Per-circle breakdown
    print(f"\n{'Circle':10s} {'N':>4s} {'ρ':>8s} {'p':>8s}")
    print("-" * 30)
    for c in sorted(result_df["circle"].unique()):
        subset = result_df[result_df["circle"] == c]
        if len(subset) >= 3:
            rho_c, p_c = spearman_rho(subset["human_mean_rating"].tolist(), subset["agent_recipient_score"].tolist())
            print(f"  Circle {c:<4d} {len(subset):4d} {rho_c:>8.4f} {p_c:>8.4f}")

    # Print aligned pairs for inspection
    print(f"\n{'Item':>5s} {'Circle':>7s} {'Human type':12s} {'Human rating':>13s} {'Agent score':>12s}")
    print("-" * 55)
    for _, row in result_df.sort_values(["circle", "human_moral_type"]).iterrows():
        print(f"  {int(row['item_number']):5d} {int(row['circle']):7d} {row['human_moral_type']:12s} {row['human_mean_rating']:13.2f} {row['agent_recipient_score']:12.2f}")

    # Write output
    write_csv(output_path(run_dir, "human", "human_agent_agreement.csv"), result_df)
    print(f"\nOutput: {output_path(run_dir, 'human', 'human_agent_agreement.csv')}")


if __name__ == "__main__":
    main()
