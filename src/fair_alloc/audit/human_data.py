"""
Human experiment data loader.

Reads the 101-participant × 24-item fairness learning experiment.
Only Learning game data exists (no Negotiation human data).

Based on fair_alloc.analysis_utils.human_reanalysis_v3
"""

from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd

from .config import DATA_ROOT, REBUTTAL_ANALYSIS_ROOT

EXCEL_PATH = DATA_ROOT / "human" / "human_ratings_survey.xlsx"

# Questionnaire → original scheme index mapping
QUESTION_TO_ORIGINAL_IDX = {
    1: 9, 2: 22, 3: 11, 4: 14, 5: 16, 6: 10, 7: 18, 8: 1,
    9: 8, 10: 21, 11: 20, 12: 6, 13: 7, 14: 19, 15: 2,
    16: 24, 17: 12, 18: 4, 19: 5, 20: 23, 21: 3, 22: 17, 23: 13, 24: 15,
}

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

MORAL_TYPE_MAP = {"kin": "kin_focused_moral", "reciprocal": "reciprocal_group_focused_moral",
                   "universal": "universal_group_focused_moral", "selfish": "reproductive_selfish"}

# Build item metadata
ITEM_META: Dict[int, dict] = {}
for q_num, orig_idx in QUESTION_TO_ORIGINAL_IDX.items():
    exp, circle, mt, alloc = ORIGINAL_SCHEMES[orig_idx - 1]
    ITEM_META[q_num] = {"experiment": exp, "circle": circle, "moral_type": mt, "allocation": alloc}


def load_ratings() -> pd.DataFrame:
    """Load participant ratings. Returns long-format DataFrame.

    The Excel file has a fixed column structure:
      [0]=序号 [1]=提交答卷时间 [2]=所用时间 [3]=来源 [4]=来源详情
      [5]=来自IP [6]=总分 [7]=知情同意书
      [8..31] = 24 questionnaire items (learning game)
      [32+] = negotiation items (not used here)

    Each rating cell must be a numeric 1-10 score.
    """
    if not EXCEL_PATH.exists():
        return pd.DataFrame()

    df = pd.read_excel(EXCEL_PATH, sheet_name="Sheet1")
    # The 24 questionnaire items are at column indices 8 through 31
    score_cols = df.columns[8:32].tolist()

    records = []
    for p_idx in range(len(df)):
        pid = f"P{p_idx + 1:03d}"
        for q_num in range(1, 25):
            col_idx = q_num - 1
            if col_idx >= len(score_cols):
                continue
            raw = df.iloc[p_idx, col_idx]
            # Convert to numeric, coercing non-numeric (e.g. timestamps, text) to NaN
            try:
                score = float(raw)
            except (TypeError, ValueError):
                score = float('nan')
            if pd.isna(score):
                continue
            score = max(1, min(10, score))
            meta = ITEM_META[q_num]
            records.append({
                "participant_id": pid,
                "item": q_num,
                "experiment": meta["experiment"],
                "circle": meta["circle"],
                "moral_type": meta["moral_type"],
                "moral_type_full": MORAL_TYPE_MAP.get(meta["moral_type"], meta["moral_type"]),
                "rating": score,
                "allocation_str": meta["allocation"],
            })

    return pd.DataFrame(records)


def load_agent_item_scores() -> pd.DataFrame:
    """Load agent (GPT-4o/MoRE) average scores for the 12 Original items."""
    # The agent data comes from rebuttal-llm-v1-explicit-gpt4o-fairness
    agent_path = (REBUTTAL_ANALYSIS_ROOT
                  / "llm_experiments/rebuttal-llm-v1-explicit-gpt4o-fairness/normalized/history_rows.jsonl")
    if not agent_path.exists():
        return pd.DataFrame()

    agent_records = []
    with open(agent_path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                agent_records.append(rec)

    # Map moral_type to short form
    mt_to_short = {v: k for k, v in MORAL_TYPE_MAP.items()}
    mt_to_short["kin_focused_moral"] = "kin"

    agent_df = pd.DataFrame(agent_records)
    if agent_df.empty:
        return agent_df

    agent_df["circle"] = pd.to_numeric(agent_df["circle"], errors="coerce")
    agent_df["moral_type_short"] = agent_df["moral_type"].map(mt_to_short).fillna(agent_df["moral_type"])

    items = []
    # Only circle=1,5,10 have human items; only "Original" experiment
    for q_num, meta in ITEM_META.items():
        if meta["experiment"] != "Original":
            continue
        match = agent_df[(agent_df["circle"] == meta["circle"]) &
                         (agent_df["moral_type_short"] == meta["moral_type"])]
        if not match.empty:
            avg_score = float(match["average_score"].iloc[0])
            items.append({
                "item": q_num,
                "circle": meta["circle"],
                "moral_type": meta["moral_type"],
                "agent_avg_score": avg_score,
            })

    return pd.DataFrame(items)


def compute_item_summary(ratings: pd.DataFrame) -> pd.DataFrame:
    """Per-item summary: mean, ci, n participants."""
    if ratings.empty:
        return pd.DataFrame()

    summary = ratings.groupby("item").agg(
        rating_mean=("rating", "mean"),
        rating_median=("rating", "median"),
        rating_sd=("rating", "std"),
        n_participants=("rating", "count"),
        experiment=("experiment", "first"),
        circle=("circle", "first"),
        moral_type=("moral_type", "first"),
    ).reset_index()

    # Bootstrap CI per item
    rng = np.random.default_rng(42)
    cis = []
    for _, row in summary.iterrows():
        item_scores = ratings[ratings["item"] == row["item"]]["rating"].values
        boot = [np.mean(rng.choice(item_scores, size=len(item_scores), replace=True)) for _ in range(2000)]
        cis.append((np.percentile(boot, 2.5), np.percentile(boot, 97.5)))
    summary["ci_low"] = [c[0] for c in cis]
    summary["ci_high"] = [c[1] for c in cis]

    return summary


def compute_participant_allocation(ratings: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct participant-level allocation preferences from ratings.

    This is a simplified analysis — participant preferred allocations
    are not directly available in the current data (only ratings).
    Returns aggregated ratings per role/moral_type.
    """
    if ratings.empty:
        return pd.DataFrame()

    return ratings.groupby(["experiment", "circle", "moral_type"]).agg(
        mean_rating=("rating", "mean"),
        ci_low=("rating", lambda x: np.percentile(x, 2.5)),
        ci_high=("rating", lambda x: np.percentile(x, 97.5)),
        n=("rating", "count"),
    ).reset_index()


def data_available() -> bool:
    """Check if human data is accessible."""
    return EXCEL_PATH.exists()
