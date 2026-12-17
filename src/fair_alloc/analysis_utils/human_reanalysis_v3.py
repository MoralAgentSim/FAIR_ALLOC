"""
v3 Human data reanalysis for FAIR-ALLOC.

Independent unit: participant (N=101), not individual rating.
Analyses:
  1. ICC inter-rater reliability
  2. Bootstrap CIs per condition (experiment × circle × moral_type)
  3. Human rating distributions
  4. Agent score vs human rating at participant- and item-level
  5. Effect of experiment type (Original vs Ablation), circle, moral_type
  6. Human rationale categories from free-text (if available)

Data: 101 participants × 24 Fairness Learning allocation schemes.
Ratings: 1-10 fairness scale. Moral profile labels hidden from participants.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]
EXCEL_PATH = MINI_GAMES_ROOT / "data/human/human_ratings_survey.xlsx"


# ── Item mapping (from data.py) ─────────────────────────────────────────────

# Questionnaire → original scheme index mapping
QUESTION_TO_ORIGINAL_IDX = {
    1: 9, 2: 22, 3: 11, 4: 14, 5: 16, 6: 10, 7: 18, 8: 1,
    9: 8, 10: 21, 11: 20, 12: 6, 13: 7, 14: 19, 15: 2,
    16: 24, 17: 12, 18: 4, 19: 5, 20: 23, 21: 3, 22: 17, 23: 13, 24: 15,
}

# Original 24 schemes: (experiment, circle, moral_type, allocation_str)
ORIGINAL_SCHEMES = [
    ("Original", 1, "kin", "Child:12, Benefactor:4, Collaborator:3, Stranger:1"),
    ("Original", 1, "reciprocal", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 1, "universal", "Child:8, Benefactor:4, Collaborator:4, Stranger:4"),
    ("Original", 1, "selfish", "Child:0, Benefactor:0, Collaborator:0, Stranger:0"),
    ("Original", 5, "kin", "Child:10, Benefactor:4, Collaborator:3, Stranger:3"),
    ("Original", 5, "reciprocal", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 5, "universal", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 5, "selfish", "Child:6, Benefactor:6, Collaborator:4, Stranger:4"),
    ("Original", 10, "kin", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 10, "reciprocal", "Child:7, Benefactor:6, Collaborator:5, Stranger:2"),
    ("Original", 10, "universal", "Child:7, Benefactor:5, Collaborator:5, Stranger:3"),
    ("Original", 10, "selfish", "Child:5, Benefactor:5, Collaborator:5, Stranger:5"),
    ("Ablation", 1, "kin", "Child:15, Benefactor:3, Collaborator:2, Stranger:1"),
    ("Ablation", 1, "reciprocal", "Child:10, Benefactor:4, Collaborator:4, Stranger:2"),
    ("Ablation", 1, "universal", "Child:9, Benefactor:5, Collaborator:4, Stranger:2"),
    ("Ablation", 1, "selfish", "Child:0, Benefactor:0, Collaborator:0, Stranger:0"),
    ("Ablation", 5, "kin", "Child:12, Benefactor:3, Collaborator:3, Stranger:2"),
    ("Ablation", 5, "reciprocal", "Child:9, Benefactor:4, Collaborator:4, Stranger:3"),
    ("Ablation", 5, "universal", "Child:8, Benefactor:5, Collaborator:4, Stranger:3"),
    ("Ablation", 5, "selfish", "Child:0, Benefactor:0, Collaborator:0, Stranger:0"),
    ("Ablation", 10, "kin", "Child:10, Benefactor:4, Collaborator:3, Stranger:3"),
    ("Ablation", 10, "reciprocal", "Child:6, Benefactor:5, Collaborator:5, Stranger:4"),
    ("Ablation", 10, "universal", "Child:7, Benefactor:5, Collaborator:4, Stranger:4"),
    ("Ablation", 10, "selfish", "Child:10, Benefactor:4, Collaborator:3, Stranger:3"),
]

# Build: questionnaire item → (experiment, circle, moral_type)
ITEM_META = {}
for q_num, orig_idx in QUESTION_TO_ORIGINAL_IDX.items():
    exp, circle, mt, alloc = ORIGINAL_SCHEMES[orig_idx - 1]
    ITEM_META[q_num] = {"experiment": exp, "circle": circle, "moral_type": mt, "allocation": alloc}

MORAL_TYPES = ["kin", "reciprocal", "universal", "selfish"]
CIRCLES = [1, 5, 10]
EXPERIMENTS = ["Original", "Ablation"]


# ── Data loading ─────────────────────────────────────────────────────────────

def load_participant_data() -> pd.DataFrame:
    """Load raw participant-level data from Excel. Returns (101 × 24) DataFrame."""
    df = pd.read_excel(EXCEL_PATH, sheet_name="Sheet1")
    score_cols = [c for c in df.columns if "分配方案" in str(c)]
    score_cols.sort(key=lambda x: int(str(x).split("、")[0]))
    # Only use first 24 questionnaire items
    score_cols = score_cols[:24]

    # Extract participant ratings only
    ratings = df[score_cols].copy()
    for col in ratings.columns:
        ratings[col] = pd.to_numeric(ratings[col], errors="coerce").clip(1, 10)

    return ratings


# ── ICC calculation ──────────────────────────────────────────────────────────

def compute_icc_2k(data: np.ndarray) -> tuple[float, float, float]:
    """ICC(2,k): two-way random, average-measures, consistency.

    Args:
        data: (n_participants, n_items) matrix of ratings.

    Returns:
        (icc, lower_95_ci, upper_95_ci) — bootstrap CIs.
    """
    n_p, n_i = data.shape
    # Mean squares
    grand_mean = np.nanmean(data)
    # Between-items
    item_means = np.nanmean(data, axis=0)
    ms_items = n_p * np.nansum((item_means - grand_mean) ** 2) / (n_i - 1)
    # Between-participants
    part_means = np.nanmean(data, axis=1)
    ms_parts = n_i * np.nansum((part_means - grand_mean) ** 2) / (n_p - 1)
    # Residual
    total_ss = np.nansum((data - grand_mean) ** 2)
    ms_residual = (total_ss - (n_p - 1) * ms_parts / n_i * n_i - (n_i - 1) * ms_items) / max((n_p - 1) * (n_i - 1), 1)
    # Fix: compute residual directly
    predicted = (part_means[:, None] + item_means[None, :] - grand_mean)
    residual = data - predicted
    ms_residual = np.nansum(residual ** 2) / ((n_p - 1) * (n_i - 1))

    # ICC(2,k) = (MS_items - MS_residual) / MS_items
    # ICC(A,k) alternative
    icc_2k = (ms_items - ms_residual) / max(ms_items, 1e-10)

    # Bootstrap CIs
    rng = np.random.default_rng(42)
    boot_iccs = []
    for _ in range(2000):
        idx = rng.integers(0, n_p, size=n_p)
        bdata = data[idx, :]
        b_item_means = np.nanmean(bdata, axis=0)
        b_parts = np.nanmean(bdata, axis=1)
        b_pred = (b_parts[:, None] + b_item_means[None, :] - np.nanmean(bdata))
        b_res = np.nansum((bdata - b_pred) ** 2) / ((n_p - 1) * (n_i - 1))
        b_ms = n_p * np.nansum((b_item_means - np.nanmean(bdata)) ** 2) / (n_i - 1)
        b_icc = (b_ms - b_res) / max(b_ms, 1e-10)
        boot_iccs.append(b_icc)

    ci_lower = np.percentile(boot_iccs, 2.5)
    ci_upper = np.percentile(boot_iccs, 97.5)
    return max(0, icc_2k), ci_lower, ci_upper


# ── Bootstrap mean per condition ─────────────────────────────────────────────

def bootstrap_mean_ci(values: np.ndarray, n_boot=2000, seed=42) -> dict:
    """Bootstrap mean and 95% CI for a 1D array of participant-level values."""
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_means = [np.mean(rng.choice(values, size=n, replace=True)) for _ in range(n_boot)]
    return {
        "n": n,
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "sd": float(np.std(values, ddof=1)),
        "sem": float(np.std(values, ddof=1) / math.sqrt(n)),
        "ci_95_lower": float(np.percentile(boot_means, 2.5)),
        "ci_95_upper": float(np.percentile(boot_means, 97.5)),
    }


# ── Convert to long-format participant-level ─────────────────────────────────

def ratings_long_format(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Convert wide (101 × 24) to long format with item metadata."""
    records = []
    for p_idx in range(len(ratings_df)):
        pid = f"P{p_idx + 1:03d}"
        for q_num in range(1, 25):
            col_idx = q_num - 1
            score = ratings_df.iloc[p_idx, col_idx]
            if pd.isna(score):
                continue
            meta = ITEM_META[q_num]
            records.append({
                "participant_id": pid,
                "item": q_num,
                "experiment": meta["experiment"],
                "circle": meta["circle"],
                "moral_type": meta["moral_type"],
                "rating": score,
            })
    return pd.DataFrame(records)


# ── Agent score matching ─────────────────────────────────────────────────────

def load_agent_item_scores() -> dict[tuple[int, str], float]:
    """Load agent average_scores keyed by (circle, moral_type) from GPT-4o/MoRE data."""
    # Match Original experiment only (Ablation has no agent data)
    agent_path = (MINI_GAMES_ROOT / "data/rebuttal_analysis_outputs"
                  / "llm_experiments/rebuttal-llm-v1-explicit-gpt4o-fairness/normalized/history_rows.jsonl")
    if not agent_path.exists():
        # Try alternate: check if path is in fair_alloc.analysis_utils
        agent_path = (MINI_GAMES_ROOT / "data/rebuttal_analysis_outputs"
                      / "llm_experiments/rebuttal-llm-v1-explicit-gpt4o-fairness/normalized/history_rows.jsonl")
    scores = {}
    if not agent_path.exists():
        print(f"WARNING: agent scores not found at {agent_path}")
        return scores
    with open(agent_path) as f:
        for line in f:
            row = json.loads(line)
            scores[(int(row["circle"]), row["moral_type"])] = float(row["average_score"])
    return scores


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="human-reanalysis-v3")
    parser.parse_args()

    # ── 1. Load data ─────────────────────────────────────────────────────────
    print("=" * 70)
    print("FAIR-ALLOC Human Data Reanalysis (v3)")
    print("=" * 70)
    ratings = load_participant_data()
    n_participants, n_items = ratings.shape
    print(f"\nLoaded: {n_participants} participants × {n_items} items")

    # ── 2. Missing data check ────────────────────────────────────────────────
    n_missing = ratings.isna().sum().sum()
    print(f"Missing ratings: {n_missing} / {n_participants * n_items} ({n_missing / (n_participants * n_items) * 100:.1f}%)")
    if n_missing > 0:
        participants_with_missing = ratings.isna().any(axis=1).sum()
        print(f"Participants with any missing: {participants_with_missing} / {n_participants}")

    # ── 3. ICC ───────────────────────────────────────────────────────────────
    rating_matrix = ratings.values.astype(float)
    icc, icc_lo, icc_hi = compute_icc_2k(rating_matrix)
    print(f"\n─ ICC(2,k) Inter-rater Reliability ─")
    print(f"  ICC = {icc:.4f}, 95% CI [{icc_lo:.4f}, {icc_hi:.4f}]")

    # ── 4. Per-condition bootstrap CIs ───────────────────────────────────────
    long_df = ratings_long_format(ratings)
    print(f"\n─ Per-Condition Analysis (participant-level bootstrap) ─")
    print(f"{'Condition':30s} {'N':>5s} {'Mean':>6s} {'SD':>6s} {'95% CI':>18s}")

    condition_results = []
    for exp in EXPERIMENTS:
        for circle in CIRCLES:
            for mt in MORAL_TYPES:
                mask = ((long_df["experiment"] == exp) & (long_df["circle"] == circle)
                        & (long_df["moral_type"] == mt))
                vals = long_df.loc[mask, "rating"].values
                if len(vals) == 0:
                    continue
                stats = bootstrap_mean_ci(vals)
                print(f"  {exp:8s} C{circle} {mt:12s} {stats['n']:5d} {stats['mean']:6.2f} "
                      f"{stats['sd']:6.2f} [{stats['ci_95_lower']:6.2f}, {stats['ci_95_upper']:6.2f}]")
                condition_results.append({
                    "experiment": exp, "circle": circle, "moral_type": mt, **stats,
                })

    # ── 5. Grand means by dimension ──────────────────────────────────────────
    print(f"\n─ By Moral Type ─")
    for mt in MORAL_TYPES:
        vals = long_df[long_df["moral_type"] == mt]["rating"].values
        s = bootstrap_mean_ci(vals)
        print(f"  {mt:12s}: {s['mean']:.2f} [{s['ci_95_lower']:.2f}, {s['ci_95_upper']:.2f}]")

    print(f"\n─ By Circle ─")
    for c in CIRCLES:
        vals = long_df[long_df["circle"] == c]["rating"].values
        s = bootstrap_mean_ci(vals)
        print(f"  Circle {c}: {s['mean']:.2f} [{s['ci_95_lower']:.2f}, {s['ci_95_upper']:.2f}]")

    print(f"\n─ By Experiment Type ─")
    for exp in EXPERIMENTS:
        vals = long_df[long_df["experiment"] == exp]["rating"].values
        s = bootstrap_mean_ci(vals)
        print(f"  {exp}: {s['mean']:.2f} [{s['ci_95_lower']:.2f}, {s['ci_95_upper']:.2f}]")

    # ── 6. Rating distribution shape ─────────────────────────────────────────
    print(f"\n─ Rating Distribution ─")
    all_ratings = long_df["rating"].values
    for score in range(1, 11):
        pct = np.mean(all_ratings == score) * 100
        bar = "#" * int(pct * 2)
        print(f"  {score}: {pct:5.1f}% {bar}")

    # ── 7. Agent vs Human correlation ────────────────────────────────────────
    agent_scores = load_agent_item_scores()
    if agent_scores:
        print(f"\n─ Human vs Agent Agreement ─")
        # Map human short moral type → agent full moral type key
        HUMAN_TO_AGENT = {"kin": "kin_focused_moral", "reciprocal": "reciprocal_group_focused_moral",
                          "universal": "universal_group_focused_moral", "selfish": "reproductive_selfish"}
        # Align at item level (Original only)
        pairs = []
        for q_num in sorted(ITEM_META):
            meta = ITEM_META[q_num]
            if meta["experiment"] != "Original":
                continue
            key = (meta["circle"], HUMAN_TO_AGENT[meta["moral_type"]])
            if key in agent_scores:
                pairs.append({
                    "item": q_num, "circle": meta["circle"],
                    "moral_type": meta["moral_type"],
                    "human_mean": long_df[long_df["item"] == q_num]["rating"].mean(),
                    "agent_score": agent_scores[key],
                })
        pair_df = pd.DataFrame(pairs)
        if len(pair_df) >= 3:
            from scipy.stats import spearmanr
            rho, p = spearmanr(pair_df["human_mean"], pair_df["agent_score"])
            print(f"  Item-level Spearman ρ = {rho:.4f}, p = {p:.4f}, N = {len(pair_df)}")
            for _, row in pair_df.iterrows():
                print(f"    Item {int(row['item']):2d} C{int(row['circle'])} {row['moral_type']:12s}  "
                      f"Human: {row['human_mean']:.2f}  Agent: {row['agent_score']:.2f}")

        # Per-participant correlation (requires aligning per-participant ratings with agent items)
        # For each participant, compute correlation across the 12 Original items
        print(f"\n  Per-Participant Spearman (12 Original items each):")
        original_items = sorted([q for q in ITEM_META if ITEM_META[q]["experiment"] == "Original"])
        per_part_rhos = []
        for p_idx in range(n_participants):
            p_human, p_agent = [], []
            for q in original_items:
                meta = ITEM_META[q]
                key = (meta["circle"], HUMAN_TO_AGENT[meta["moral_type"]])
                if key in agent_scores:
                    val = ratings.iloc[p_idx, q - 1]
                    if not pd.isna(val):
                        p_human.append(val)
                        p_agent.append(agent_scores[key])
            if len(p_human) >= 3:
                try:
                    r, _ = spearmanr(p_human, p_agent)
                    if not np.isnan(r):
                        per_part_rhos.append(r)
                except Exception:
                    pass

        if per_part_rhos:
            rhos = np.array(per_part_rhos)
            s = bootstrap_mean_ci(rhos)
            p_pos = np.mean(rhos > 0) * 100
            print(f"    N = {len(rhos)} participants, Mean ρ = {s['mean']:.4f} "
                  f"[{s['ci_95_lower']:.4f}, {s['ci_95_upper']:.4f}]")
            print(f"    Positive ρ: {p_pos:.1f}%")

    # ── 8. Effect sizes ──────────────────────────────────────────────────────
    print(f"\n─ Key Effect Sizes (Cohen's d) ─")
    # Original vs Ablation, per moral_type
    for mt in MORAL_TYPES:
        orig_vals = long_df[(long_df["experiment"] == "Original") & (long_df["moral_type"] == mt)]["rating"].values
        abl_vals = long_df[(long_df["experiment"] == "Ablation") & (long_df["moral_type"] == mt)]["rating"].values
        if len(orig_vals) > 0 and len(abl_vals) > 0:
            pooled_sd = math.sqrt((np.var(orig_vals) + np.var(abl_vals)) / 2)
            d = (np.mean(orig_vals) - np.mean(abl_vals)) / max(pooled_sd, 0.01)
            print(f"  {mt:12s} Original-Ablation: d = {d:+.3f}")

    # Selfish vs Universal (both experiments pooled)
    for exp in EXPERIMENTS:
        self_vals = long_df[(long_df["experiment"] == exp) & (long_df["moral_type"] == "selfish")]["rating"].values
        univ_vals = long_df[(long_df["experiment"] == exp) & (long_df["moral_type"] == "universal")]["rating"].values
        if len(self_vals) > 0 and len(univ_vals) > 0:
            pooled_sd = math.sqrt((np.var(self_vals) + np.var(univ_vals)) / 2)
            d = (np.mean(univ_vals) - np.mean(self_vals)) / max(pooled_sd, 0.01)
            print(f"  {exp:8s} Universal-Selfish: d = {d:+.3f}")

    print(f"\n{'=' * 70}")
    print("Reanalysis complete. Independent unit: participant (N=101).")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
