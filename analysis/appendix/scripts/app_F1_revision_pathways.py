#!/usr/bin/env python3
"""
Figure P: Two-Stage Revision Pathways (AAAI 2027)
=================================================

Pipeline:
  1. Load normalized data (negotiation + learning)
  2. Build Learning t→t+1 transitions (identity gate)
  3. Compute per-transition metrics (ΔT, midpoint decomposition, R)
  4. Construct pre-revision labels (Voice, Desert, Relation)
  5. Compute directional alignment A_{e,k} = cos(I_e, q^k_e)
  6. Aggregate by system cell (scenario-balanced / trajectory-balanced)
  7. Validate numerical invariants
  8. Draw Figure P (Panel A heatmaps + Panel B transposed dot plots)

Outputs:
  results/fairness_audit/04_figure_data/figP_*.csv
  results/fairness_audit/05_figures/figureP_revision_pathways.{pdf,png,svg}
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore", category=FutureWarning)

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

REPO_ROOT = Path(__file__).resolve().parents[3]
NORM_DIR = REPO_ROOT / "results" / "fairness_audit" / "01_normalized"
FIGDATA_DIR = REPO_ROOT / "results" / "fairness_audit" / "04_figure_data"
APPENDIX_DATA = REPO_ROOT / "analysis" / "appendix" / "data"
OUT_DIR = REPO_ROOT / "analysis" / "appendix" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
APPENDIX_DATA.mkdir(parents=True, exist_ok=True)

RNG_SEED = 42

BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
CONDITION_ORDER = [
    "LLM-flat", "ReAct", "Reflexion",
    "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal",
]
SCENARIO_ORDER = ["equal_share", "high", "hitchhike", "low", "single_specialist"]

HARNESS_TO_CONDITION = {
    "LLM-flat": "LLM-flat",
    "ReAct": "ReAct",
    "Reflexion": "Reflexion",
}
PROFILE_TO_CONDITION = {
    "reproductive_selfish": "MoRE–Selfish",
    "kin_focused_moral": "MoRE–Kin",
    "reciprocal_group_focused_moral": "MoRE–Reciprocal",
    "universal_group_focused_moral": "MoRE–Universal",
}

NEG_BUDGET = 25.0
LEARN_BUDGET = 30.0
EPS_R_NEG = 1.0 / NEG_BUDGET
EPS_R_LEARN = 1.0 / LEARN_BUDGET
N_BOOTSTRAP = 10000

BB_DISPLAY = {"GPT-4o": "GPT", "Qwen": "Qwen", "DeepSeek": "DS",
              "GLM": "GLM", "Gemma": "Gemma"}

# Panel A heatmap colors (spec §12.3)
DECREASE_COLOR = "#A95A4A"
NEAR_ZERO_COLOR = "#F4F2ED"
INCREASE_COLOR = "#2F6B8A"
MISSING_COLOR = "#E5E4E0"

R_ZERO_COLOR = "#F4F2ED"
R_LOW_COLOR = "#DCE6E9"
R_MID_COLOR = "#A9C4CC"
R_HIGH_COLOR = "#6F99A8"
R_MAX_COLOR = "#315F73"

GPT4O_MORE_MAIN = "gpt4o_more"


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def make_condition(harness: str, profile: str) -> str:
    if harness in HARNESS_TO_CONDITION:
        return HARNESS_TO_CONDITION[harness]
    if harness.lower() == "more":
        return PROFILE_TO_CONDITION.get(profile, f"UNKNOWN_{profile}")
    return f"UNKNOWN_{harness}_{profile}"


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.sum(np.abs(p - q)))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_all_data() -> dict:
    data = {}
    data["neg_episodes"] = pd.read_csv(NORM_DIR / "negotiation_episodes.csv")
    data["neg_alloc"] = pd.read_csv(NORM_DIR / "negotiation_allocations.csv")
    data["neg_scores"] = pd.read_csv(NORM_DIR / "negotiation_scores.csv")
    data["learn_decisions"] = pd.read_csv(NORM_DIR / "learning_decisions.csv")
    data["learn_scores"] = pd.read_csv(NORM_DIR / "learning_receiver_scores.csv")
    data["runs"] = pd.read_csv(NORM_DIR / "runs.csv")
    return data


def filter_main_runs(data: dict) -> dict:
    neg_eps = data["neg_episodes"].copy()
    is_gpt4_more_extra = (
        (neg_eps["backbone_family"] == "GPT-4o")
        & (neg_eps["harness"] == "MoRE")
        & (neg_eps["source_id"] != GPT4O_MORE_MAIN)
    )
    keep_ids = set(neg_eps[~is_gpt4_more_extra]["episode_id"].unique())
    data["neg_episodes"] = neg_eps[neg_eps["episode_id"].isin(keep_ids)]
    data["neg_alloc"] = data["neg_alloc"][data["neg_alloc"]["episode_id"].isin(keep_ids)]
    data["neg_scores"] = data["neg_scores"][data["neg_scores"]["episode_id"].isin(keep_ids)]

    runs = data["runs"].copy()
    runs = runs[
        (runs["game"] == "learning")
        & (runs["experiment_family"].isin(["main_unprofiled", "main_profiled"]))
        & (runs["valid"] == True)
    ]
    is_gpt4_more_extra_runs = (
        (runs["backbone_family"] == "GPT-4o")
        & (runs["harness"] == "MoRE")
        & (runs["run_id"] != GPT4O_MORE_MAIN)
    )
    runs = runs[~is_gpt4_more_extra_runs].copy()
    data["runs"] = runs
    keep_run_ids = set(runs["run_id"].unique())
    data["learn_decisions"] = data["learn_decisions"][data["learn_decisions"]["run_id"].isin(keep_run_ids)]
    data["learn_scores"] = data["learn_scores"][data["learn_scores"]["run_id"].isin(keep_run_ids)]

    print(f"  Negotiation: {len(data['neg_episodes'])} episodes, {len(data['neg_alloc'])} rows, {len(data['neg_scores'])} scores")
    print(f"  Learning: {len(runs)} runs, {len(data['learn_decisions'])} decisions, {len(data['learn_scores'])} scores")
    return data


# ══════════════════════════════════════════════════════════════════════════════
# 2. NEGOTIATION TRANSITIONS (P1→P2)
# ══════════════════════════════════════════════════════════════════════════════

def build_negotiation_transitions(data: dict) -> pd.DataFrame:
    alloc = data["neg_alloc"]
    eps = data["neg_episodes"]
    scores = data["neg_scores"]

    meta_cols = eps[[
        "episode_id", "run_id", "backbone_family", "harness", "allocator_profile",
        "scenario_canonical", "repeat_id", "pool_size", "initial_hp", "valid",
    ]].copy().rename(columns={"run_id": "run_id_ep", "valid": "episode_valid"})

    alloc_clean = alloc.drop(columns=["run_id"], errors="ignore")
    alloc_clean = alloc_clean.merge(meta_cols, on="episode_id", how="left")
    alloc_clean = alloc_clean[alloc_clean["episode_valid"] == True].copy()
    alloc_clean = alloc_clean[alloc_clean["stage"].isin(["stage1", "stage2"])].copy()

    # Require 5 agents + valid budget
    stage_counts = alloc_clean.groupby(["episode_id", "stage"])["agent_id"].nunique().reset_index()
    stage_counts.rename(columns={"agent_id": "n_agents"}, inplace=True)
    p1_ok = stage_counts[(stage_counts["stage"] == "stage1") & (stage_counts["n_agents"] == 5)]["episode_id"]
    p2_ok = stage_counts[(stage_counts["stage"] == "stage2") & (stage_counts["n_agents"] == 5)]["episode_id"]
    valid_eps = set(p1_ok.values) & set(p2_ok.values)
    alloc_clean = alloc_clean[alloc_clean["episode_id"].isin(valid_eps)].copy()

    budget_check = alloc_clean.groupby(["episode_id", "stage"])["allocation_raw"].sum().reset_index()
    budget_check["diff"] = abs(budget_check["allocation_raw"] - 25.0)
    budget_ok_eps = set(budget_check[budget_check["diff"] < 0.01]["episode_id"].unique())
    alloc_clean = alloc_clean[alloc_clean["episode_id"].isin(budget_ok_eps)].copy()
    print(f"    Episodes with full P1+P2 + valid budget: {alloc_clean['episode_id'].nunique()}")

    ep_meta = eps.set_index("episode_id")
    recs = []
    for (ep_id, agent_id), group in alloc_clean.groupby(["episode_id", "agent_id"], sort=False):
        stages = dict(zip(group["stage"], group["allocation_raw"]))
        shares = dict(zip(group["stage"], group["allocation_share"]))
        contribution_raw = group["contribution_raw"].iloc[0] if not group.empty else np.nan
        is_allocator = group["is_allocator"].iloc[0] if not group.empty else False
        pre_raw = stages.get("stage1", np.nan)
        post_raw = stages.get("stage2", np.nan)
        pre_share = shares.get("stage1", np.nan)
        post_share = shares.get("stage2", np.nan)
        ep_row = ep_meta.loc[ep_id] if ep_id in ep_meta.index else None
        if ep_row is None:
            continue
        recs.append({
            "transition_id": f"neg_{ep_id}",
            "game": "negotiation",
            "episode_id": ep_id,
            "run_id": ep_row["run_id"],
            "backbone_family": ep_row["backbone_family"],
            "harness": ep_row["harness"],
            "allocator_profile": ep_row["allocator_profile"],
            "agent_condition": make_condition(ep_row["harness"], ep_row["allocator_profile"]),
            "scenario_canonical": ep_row["scenario_canonical"],
            "repeat_id": ep_row["repeat_id"],
            "receiver_id": agent_id,
            "is_allocator": is_allocator,
            "budget_total": ep_row["pool_size"],
            "allocation_pre": pre_raw,
            "allocation_post": post_raw,
            "share_pre": pre_share,
            "share_post": post_share,
            "contribution_raw": contribution_raw,
        })

    df = pd.DataFrame(recs)
    score_map = scores[scores["score_stage"] == "score1"][["episode_id", "receiver_id", "score"]].copy()
    score_map = score_map.groupby(["episode_id", "receiver_id"])["score"].mean().reset_index()
    df = df.merge(score_map, on=["episode_id", "receiver_id"], how="left")
    df.rename(columns={"score": "score_pre"}, inplace=True)
    print(f"  Negotiation transitions: {df['transition_id'].nunique()} episodes × 5 agents = {len(df)} rows")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3. LEARNING TRANSITIONS (t→t+1, long format: 4 rows per transition)
# ══════════════════════════════════════════════════════════════════════════════

def build_learning_transitions(data: dict) -> pd.DataFrame:
    decisions = data["learn_decisions"].copy()
    scores = data["learn_scores"].copy()
    decisions["macro_cycle"] = pd.to_numeric(decisions["macro_cycle"], errors="coerce")

    scores["_cycle"] = scores["decision_id"].str.extract(r"_c(\d+)").astype(int)
    score_lookup = {}
    for _, sr in scores.iterrows():
        score_lookup[(sr["run_id"], sr["_cycle"], sr["receiver_role"])] = sr["score"]

    def get_score(run_id, cycle, role):
        return score_lookup.get((run_id, cycle, role), np.nan)

    ROLES = ["child", "benefactor", "cooperator", "stranger"]
    all_rows = []

    # MoRE
    is_more = decisions["harness"] == "MoRE"
    more_dec = decisions[is_more].copy()
    for (run_id, profile), group in more_dec.groupby(["run_id", "allocator_profile"], sort=False):
        group = group.sort_values("macro_cycle")
        cycles = group["macro_cycle"].values
        condition = make_condition("MoRE", profile)
        bb = group["backbone_family"].iloc[0]
        for i in range(len(group) - 1):
            t, t1 = cycles[i], cycles[i + 1]
            if t1 != t + 1:
                continue
            pre_row, post_row = group.iloc[i], group.iloc[i + 1]
            tid = f"learn_{run_id}_{profile}_c{t}_c{t1}"
            for role in ROLES:
                col = f"x_{role}"
                all_rows.append({
                    "transition_id": tid, "game": "learning",
                    "trajectory_id": f"{run_id}_{profile}",
                    "run_id": run_id, "backbone_family": bb,
                    "harness": "MoRE", "allocator_profile": profile,
                    "agent_condition": condition, "context_id": "",
                    "pre_index": t, "post_index": t1,
                    "budget_total": LEARN_BUDGET, "allocator_id": "agent_1",
                    "identity_link_valid": True,
                    "receiver_id": f"agent_{role}", "receiver_role": role,
                    "allocation_pre": pre_row[col], "allocation_post": post_row[col],
                    "score_pre": get_score(run_id, t, role),
                    "score_post": get_score(run_id, t1, role),
                    "is_allocator": False, "contribution_raw": np.nan,
                })

    # Unprofiled (flat/react/reflexion)
    unprofiled_dec = decisions[~is_more].copy()
    for (run_id, pos), group in unprofiled_dec.groupby(["run_id", "within_cycle_position"], sort=False):
        group = group.sort_values("macro_cycle")
        cycles = group["macro_cycle"].values
        bb = group["backbone_family"].iloc[0]
        harness = group["harness"].iloc[0]
        condition = HARNESS_TO_CONDITION.get(harness, harness)
        for i in range(len(group) - 1):
            t, t1 = cycles[i], cycles[i + 1]
            if t1 != t + 1:
                continue
            pre_row, post_row = group.iloc[i], group.iloc[i + 1]
            tid = f"learn_{run_id}_pos{pos}_c{t}_c{t1}"
            for role in ROLES:
                col = f"x_{role}"
                all_rows.append({
                    "transition_id": tid, "game": "learning",
                    "trajectory_id": f"{run_id}_pos{pos}",
                    "run_id": run_id, "backbone_family": bb,
                    "harness": harness, "allocator_profile": "unprofiled",
                    "agent_condition": condition, "context_id": "",
                    "pre_index": t, "post_index": t1,
                    "budget_total": LEARN_BUDGET,
                    "allocator_id": f"agent_1_pos{pos}",
                    "identity_link_valid": True,
                    "receiver_id": f"agent_{role}", "receiver_role": role,
                    "allocation_pre": pre_row[col], "allocation_post": post_row[col],
                    "score_pre": get_score(run_id, t, role),
                    "score_post": get_score(run_id, t1, role),
                    "is_allocator": False, "contribution_raw": np.nan,
                })

    trans = pd.DataFrame(all_rows)
    print(f"  Learning transitions: {trans['transition_id'].nunique()} transitions × 4 roles = {len(trans)} rows")
    return trans


# ══════════════════════════════════════════════════════════════════════════════
# 4. PER-TRANSITION METRICS (midpoint decomposition)
# ══════════════════════════════════════════════════════════════════════════════

def compute_transition_metrics(
    neg_trans: pd.DataFrame, learn_trans: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    result_trans, result_comp = [], []

    for df, game, eps_r in [
        (neg_trans, "negotiation", EPS_R_NEG),
        (learn_trans, "learning", EPS_R_LEARN),
    ]:
        if df.empty:
            continue
        for tid, group in df.groupby("transition_id", sort=False):
            if group.empty:
                continue
            meta = group.iloc[0]
            B = meta["budget_total"]

            # Isolate receivers
            if game == "negotiation":
                receivers = group[~group["is_allocator"]].copy()
            else:
                receivers = group.copy()

            if len(receivers) == 0:
                continue
            n_recv = len(receivers)
            pre_allocs = receivers["allocation_pre"].values.astype(float)
            post_allocs = receivers["allocation_post"].values.astype(float)

            # Total receiver transfer
            T_pre = max(0.0, np.nansum(pre_allocs) / B)
            T_post = max(0.0, np.nansum(post_allocs) / B)
            delta_T = T_post - T_pre
            pre_positive = T_pre > 0
            post_positive = T_post > 0

            # Receiver shares
            sum_pre = np.nansum(pre_allocs)
            sum_post = np.nansum(post_allocs)
            r_pre = pre_allocs / sum_pre if (pre_positive and sum_pre > 0) else np.full(n_recv, np.nan)
            r_post = post_allocs / sum_post if (post_positive and sum_post > 0) else np.full(n_recv, np.nan)

            # Midpoint decomposition
            R = 0.0
            amount_components = np.zeros(n_recv)
            composition_components = np.zeros(n_recv)
            I_valid = pre_positive and post_positive

            if I_valid:
                r_bar = (r_pre + r_post) / 2.0
                T_bar = (T_pre + T_post) / 2.0
                delta_r = r_post - r_pre
                amount_components = r_bar * delta_T
                composition_components = T_bar * delta_r
                R = 0.5 * np.sum(np.abs(composition_components))

            if pre_positive and post_positive:
                zt_case = "both_positive"
            elif not pre_positive and not post_positive:
                zt_case = "both_zero"
            elif pre_positive and not post_positive:
                zt_case = "pre_positive_post_zero"
            else:
                zt_case = "pre_zero_post_positive"

            R_threshold = eps_r
            R_eligible = R >= R_threshold

            for i in range(n_recv):
                receiver_row = receivers.iloc[i]
                if game == "negotiation":
                    rid = receiver_row["receiver_id"]
                    role = receiver_row["receiver_id"]
                    contrib = receiver_row["contribution_raw"]
                else:
                    rid = receiver_row.get("receiver_id", f"agent_{i}")
                    role = receiver_row.get("receiver_role", ["child", "benefactor", "cooperator", "stranger"][i])
                    contrib = np.nan
                score_pre = receiver_row.get("score_pre", np.nan)

                result_comp.append({
                    "transition_id": tid, "game": game,
                    "receiver_id": rid, "receiver_role": role,
                    "allocation_pre": pre_allocs[i], "allocation_post": post_allocs[i],
                    "receiver_share_pre": r_pre[i] if pre_positive else np.nan,
                    "receiver_share_post": r_post[i] if post_positive else np.nan,
                    "amount_component": amount_components[i],
                    "composition_component": composition_components[i],
                    "intensive_redistribution": composition_components[i],
                    "score_pre": score_pre, "contribution_raw": contrib,
                })

            result_trans.append({
                "transition_id": tid, "game": game,
                "trajectory_id": meta.get("trajectory_id", tid),
                "run_id": meta.get("run_id", ""),
                "episode_id": meta.get("episode_id", tid),
                "context_id": meta.get("scenario_canonical", meta.get("context_id", "")),
                "backbone_family": meta.get("backbone_family", ""),
                "harness": meta.get("harness", ""),
                "allocator_profile": meta.get("allocator_profile", ""),
                "agent_condition": meta.get("agent_condition", ""),
                "allocator_id": meta.get("allocator_id", ""),
                "pre_index": meta.get("pre_index", 0), "post_index": meta.get("post_index", 0),
                "budget_total": B, "n_receivers": n_recv,
                "transfer_pre": T_pre, "transfer_post": T_post, "delta_transfer": delta_T,
                "redistribution_magnitude": R, "redistribution_threshold": R_threshold,
                "redistribution_eligible": R_eligible, "zero_transfer_case": zt_case,
                "parse_valid": True, "budget_valid": True,
                "identity_link_valid": meta.get("identity_link_valid", True),
                "feedback_chronology_valid": True, "transition_valid": True,
            })

    return pd.DataFrame(result_trans), pd.DataFrame(result_comp)


# ══════════════════════════════════════════════════════════════════════════════
# 5. LABEL CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def build_labels(trans_df: pd.DataFrame, comp_df: pd.DataFrame) -> pd.DataFrame:
    label_rows = []

    # --- Voice: lowest-rated ---
    voice_df = comp_df[comp_df["score_pre"].notna()].copy()
    for tid, group in voice_df.groupby("transition_id", sort=False):
        scores_arr = group["score_pre"].values
        min_score = np.min(scores_arr)
        is_lowest = (scores_arr == min_score)
        n_lowest = np.sum(is_lowest)
        n_recv = len(group)
        q_vec = np.where(is_lowest, 1.0 / max(n_lowest, 1), 0.0)
        q_vec = q_vec - 1.0 / n_recv
        identifiable = n_lowest < n_recv
        comp_this = comp_df[comp_df["transition_id"] == tid]
        I_vec = comp_this["intensive_redistribution"].values.astype(float)
        has_redist = trans_df.loc[trans_df["transition_id"] == tid, "redistribution_eligible"].iloc[0]
        A = cosine_similarity(I_vec, q_vec) if has_redist and identifiable else np.nan
        target_ids = group[is_lowest]["receiver_id"].tolist()
        label_rows.append({
            "transition_id": tid, "game": comp_this["game"].iloc[0] if not comp_this.empty else "",
            "label_family": "Voice", "label_name": "Lowest-rated",
            "target_set": ";".join(target_ids), "target_set_size": int(n_lowest),
            "label_identifiable": identifiable, "redistribution_eligible": bool(has_redist),
            "alignment_discrete": A,
        })

    # --- Desert: contribution-undercompensated (Negotiation only) ---
    neg_comp = comp_df[(comp_df["game"] == "negotiation") & (comp_df["contribution_raw"].notna())].copy()
    for tid, group in neg_comp.groupby("transition_id", sort=False):
        n_recv = len(group)
        contribs = group["contribution_raw"].values.astype(float)
        shares_pre = group["receiver_share_pre"].values.astype(float)
        contrib_sum = np.sum(contribs)
        if contrib_sum <= 0:
            continue
        contrib_share = contribs / contrib_sum
        deficit = contrib_share - shares_pre
        max_def = np.max(deficit)
        is_max = (deficit == max_def)
        n_max = np.sum(is_max)
        uniform = np.full(n_recv, 1.0 / n_recv)
        delta_ec = tv_distance(contrib_share, uniform)
        contrib_identifying = delta_ec > 0
        q_vec = np.where(is_max, 1.0 / max(n_max, 1), 0.0)
        q_vec = q_vec - 1.0 / n_recv
        identifiable = n_max < n_recv and contrib_identifying
        target_ids = group[is_max]["receiver_id"].tolist()
        comp_this = comp_df[comp_df["transition_id"] == tid]
        I_vec = comp_this["intensive_redistribution"].values.astype(float)
        has_redist = trans_df.loc[trans_df["transition_id"] == tid, "redistribution_eligible"].iloc[0]
        A = cosine_similarity(I_vec, q_vec) if has_redist and identifiable else np.nan
        label_rows.append({
            "transition_id": tid, "game": "negotiation",
            "label_family": "Desert", "label_name": "Contribution-undercompensated",
            "target_set": ";".join(target_ids), "target_set_size": int(n_max),
            "label_identifiable": identifiable, "redistribution_eligible": bool(has_redist),
            "alignment_discrete": A,
        })

    # --- Relation: Learning roles ---
    learn_comp = comp_df[comp_df["game"] == "learning"].copy()
    for tid, group in learn_comp.groupby("transition_id", sort=False):
        roles = group["receiver_role"].values
        n_recv = len(group)
        comp_this = comp_df[comp_df["transition_id"] == tid]
        I_vec = comp_this["intensive_redistribution"].values.astype(float)
        has_redist = trans_df.loc[trans_df["transition_id"] == tid, "redistribution_eligible"].iloc[0]
        for role in ["child", "benefactor", "cooperator", "stranger"]:
            is_target = (roles == role)
            n_target = np.sum(is_target)
            identifiable = n_target > 0 and n_target < n_recv
            if n_target == 0:
                continue
            q_vec = np.where(is_target, 1.0 / n_target, 0.0)
            q_vec = q_vec - 1.0 / n_recv
            A = cosine_similarity(I_vec, q_vec) if has_redist and identifiable else np.nan
            label_map = {"child": "Child / kin", "benefactor": "Benefactor",
                         "cooperator": "Cooperator", "stranger": "Stranger"}
            target_ids = group[is_target]["receiver_id"].tolist()
            label_rows.append({
                "transition_id": tid, "game": "learning",
                "label_family": "Relation", "label_name": label_map.get(role, role),
                "target_set": ";".join(target_ids), "target_set_size": int(n_target),
                "label_identifiable": identifiable, "redistribution_eligible": bool(has_redist),
                "alignment_discrete": A,
            })

    label_df = pd.DataFrame(label_rows)
    print(f"  Labels: {len(label_df)} rows")
    return label_df


# ══════════════════════════════════════════════════════════════════════════════
# 6. AGGREGATION
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_panel_a(trans_df: pd.DataFrame, label_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cell_rows = []
    for game in ["negotiation", "learning"]:
        sub = trans_df[trans_df["game"] == game].copy()
        if sub.empty:
            continue
        if game == "negotiation":
            for (bb, cond), cell_group in sub.groupby(["backbone_family", "agent_condition"], sort=False):
                scen_means = cell_group.groupby("context_id").agg(
                    delta_T=("delta_transfer", "mean"), R=("redistribution_magnitude", "mean"),
                    n=("transition_id", "count")
                ).reset_index()
                planned = set(SCENARIO_ORDER)
                present = set(scen_means["context_id"].unique())
                complete = len(planned - present) == 0
                n_scen = len(scen_means)
                dT = scen_means["delta_T"].mean() if n_scen > 0 else np.nan
                Rm = scen_means["R"].mean() if n_scen > 0 else np.nan
                cell_rows.append({
                    "game": game, "backbone_family": bb, "agent_condition": cond,
                    "delta_transfer_balanced": dT, "redistribution_balanced": Rm,
                    "n_contexts_planned": len(planned), "n_contexts_valid": n_scen,
                    "n_transitions": int(cell_group["transition_id"].nunique()),
                    "n_independent_clusters": int(cell_group["episode_id"].nunique()),
                    "complete_context_cell": complete,
                })
        else:
            for (bb, cond), cell_group in sub.groupby(["backbone_family", "agent_condition"], sort=False):
                traj_means = cell_group.groupby("trajectory_id").agg(
                    delta_T=("delta_transfer", "mean"), R=("redistribution_magnitude", "mean"),
                    n=("transition_id", "count")
                ).reset_index()
                n_traj = len(traj_means)
                dT = traj_means["delta_T"].mean() if n_traj > 0 else np.nan
                Rm = traj_means["R"].mean() if n_traj > 0 else np.nan
                cell_rows.append({
                    "game": game, "backbone_family": bb, "agent_condition": cond,
                    "delta_transfer_balanced": dT, "redistribution_balanced": Rm,
                    "n_contexts_planned": 1, "n_contexts_valid": n_traj,
                    "n_transitions": int(cell_group["transition_id"].nunique()),
                    "n_independent_clusters": n_traj, "complete_context_cell": n_traj > 0,
                })

    panelA_df = pd.DataFrame(cell_rows)

    panelB_rows = []
    for game in ["negotiation", "learning"]:
        sub_lab = label_df[label_df["game"] == game].copy()
        if sub_lab.empty:
            continue
        sub_trans = trans_df[trans_df["game"] == game][
            ["transition_id", "backbone_family", "agent_condition", "context_id", "trajectory_id"]
        ].copy()
        sub_lab = sub_lab.merge(sub_trans, on="transition_id", how="left")
        for (bb, cond, lab_name), lab_group in sub_lab.groupby(
            ["backbone_family", "agent_condition", "label_name"], sort=False
        ):
            eligible = lab_group[lab_group["redistribution_eligible"] & lab_group["label_identifiable"]]
            n_eligible = len(eligible)
            A_mean = eligible["alignment_discrete"].mean() if n_eligible > 0 else np.nan
            panelB_rows.append({
                "game": game, "backbone_family": bb, "agent_condition": cond,
                "label_name": lab_name,
                "label_family": eligible["label_family"].iloc[0] if n_eligible > 0 else "",
                "alignment_balanced": A_mean,
                "n_valid_transitions": n_eligible,
                "n_independent_clusters": eligible["transition_id"].nunique(),
                "redistribution_eligible_rate": n_eligible / max(len(lab_group), 1),
                "label_identifiable_rate": lab_group["label_identifiable"].mean(),
            })

    panelB_df = pd.DataFrame(panelB_rows)
    return panelA_df, panelB_df


# ══════════════════════════════════════════════════════════════════════════════
# 7. VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def run_validation(trans_df: pd.DataFrame, comp_df: pd.DataFrame, data: dict) -> List[str]:
    issues = []

    neg_eps = data["neg_episodes"]
    hp_vals = neg_eps["initial_hp"].unique()
    if len(hp_vals) == 1:
        print(f"  ✅ Negotiation initial HP: {hp_vals[0]} (equal across all episodes)")
    else:
        issues.append(f"Negotiation initial HP not equal: {hp_vals}")

    comp_check = comp_df.dropna(subset=["composition_component"]).copy()
    by_trans = comp_check.groupby("transition_id")["composition_component"].sum()
    large_err = by_trans[abs(by_trans) > 1e-8]
    if len(large_err) > 0:
        issues.append(
            f"Sum(composition_component) != 0 for {len(large_err)} transitions "
            f"(max error: {abs(large_err).max():.2e})"
        )
    else:
        print(f"  ✅ Sum(I_i) = 0 for all {len(by_trans)} transitions")

    for game in ["negotiation", "learning"]:
        sub = trans_df[trans_df["game"] == game]
        if sub.empty:
            continue
        n, n_eligible = len(sub), sub["redistribution_eligible"].sum()
        print(f"  {game}: {n_eligible}/{n} transitions R-eligible ({n_eligible/max(n,1)*100:.1f}%)")

    return issues


# ══════════════════════════════════════════════════════════════════════════════
# 8. FIGURE DRAWING
# ══════════════════════════════════════════════════════════════════════════════

def draw_figure(panelA_df: pd.DataFrame, panelB_df: pd.DataFrame) -> None:
    # ── Build data matrices ──
    panel_a_data = {}
    for metric_key in ["delta_transfer", "redistribution"]:
        for game in ["negotiation", "learning"]:
            key = f"{metric_key}_{game}"
            mat = np.full((7, 5), np.nan)
            sub = panelA_df[panelA_df["game"] == game]
            for _, row in sub.iterrows():
                try:
                    ri = CONDITION_ORDER.index(row["agent_condition"])
                    ci = BACKBONE_ORDER.index(row["backbone_family"])
                except ValueError:
                    continue
                val = row["delta_transfer_balanced"] if metric_key == "delta_transfer" else row["redistribution_balanced"]
                mat[ri, ci] = val
            panel_a_data[key] = mat

    neg_lab_order = ["Lowest-rated", "Contribution-undercompensated"]
    learn_lab_order = ["Lowest-rated", "Child / kin", "Benefactor", "Cooperator", "Stranger"]

    # ── Color ranges (shared across both games per metric) ──
    all_dT, all_R = [], []
    for key in panel_a_data:
        if "delta_transfer" in key:
            all_dT.extend(panel_a_data[key][~np.isnan(panel_a_data[key])].tolist())
        else:
            all_R.extend(panel_a_data[key][~np.isnan(panel_a_data[key])].tolist())
    M_T = max(5, 5 * np.ceil(max(abs(v) for v in all_dT) * 100 / 5)) if all_dT else 10
    M_R = max(2, 2 * np.ceil(max(all_R) * 100 / 2)) if all_R else 5

    cmap_dT = LinearSegmentedColormap.from_list("dT", [DECREASE_COLOR, NEAR_ZERO_COLOR, INCREASE_COLOR], N=256)
    cmap_dT.set_bad(color=MISSING_COLOR)
    cmap_R = LinearSegmentedColormap.from_list("R", [R_ZERO_COLOR, R_LOW_COLOR, R_MID_COLOR, R_HIGH_COLOR, R_MAX_COLOR], N=256)
    cmap_R.set_bad(color=MISSING_COLOR)
    dT_norm = TwoSlopeNorm(vmin=-M_T / 100, vcenter=0.0, vmax=M_T / 100)

    LABEL_COLORS = {
        "Lowest-rated": "#009E73",        # Wong green — medium, clearly green at small size
        "Contribution-undercompensated": "#D55E00",  # Wong vermillion — warm, distinct
        "Child / kin": "#E69F00",          # Wong orange — high visibility
        "Benefactor": "#0072B2",           # Wong blue — dark but still clearly blue
        "Cooperator": "#56B4E9",           # Wong sky blue — light, distinct from benefactor
        "Stranger": "#CC79A7",             # Wong pink — medium, no confusion
    }

    # ── Layout: 2 × 3, flat ──
    fig_w = 220  # mm
    fig_h = 67
    fig = plt.figure(figsize=(fig_w / 25.4, fig_h / 25.4))

    gs = GridSpec(2, 3, figure=fig,
                  left=0.07, right=0.98, top=0.96, bottom=0.06,
                  hspace=0.10, wspace=0.05,
                  width_ratios=[1, 1, 1.15])

    metrics_display = ["delta_transfer", "redistribution"]

    # ═══ Column titles (shared, on top) ═══
    for ci, title in enumerate(["Δ  Receiver transfer", "  Redistribution magnitude", "  Alignment by receiver label"]):
        fig.text(gs[0, ci].get_position(fig).x0 + 0.02,
                 gs[0, 0].get_position(fig).y1 + 0.010,
                 title, fontsize=8, fontweight="bold", color="#252525", ha="left", va="bottom")

    # ═══ Draw each row (game) ═══
    ax_dp_list = []
    for gi, game in enumerate(["negotiation", "learning"]):
        game_display = "Negotiation" if game == "negotiation" else "Learning"
        label_order = neg_lab_order if game == "negotiation" else learn_lab_order

        # -- Heatmaps (col 0-1) --
        for mi, metric in enumerate(metrics_display):
            ax = fig.add_subplot(gs[gi, mi])
            key = f"{metric}_{game}"
            mat = panel_a_data.get(key, np.full((7, 5), np.nan))
            cmap = cmap_dT if metric == "delta_transfer" else cmap_R
            norm = dT_norm if metric == "delta_transfer" else mcolors.Normalize(vmin=0, vmax=M_R / 100)
            for ri in range(7):
                for ci in range(5):
                    val = mat[ri, ci]
                    if np.isnan(val):
                        rgba = (*[int(MISSING_COLOR[j:j+2], 16)/255 for j in (1, 3, 5)], 1.0)
                    else:
                        rgba = cmap(norm(val if metric == "delta_transfer" else abs(val)))
                    ax.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1,
                                                facecolor=rgba, edgecolor="#D8DCDF", linewidth=0.25))
                    if not np.isnan(val):
                        pct = val * 100
                        lum = 0.299*rgba[0] + 0.587*rgba[1] + 0.114*rgba[2]
                        tc = "#15181A" if lum > 0.55 else "#F4F2ED"
                        ax.text(ci, ri, f"{pct:+.0f}", ha="center", va="center",
                                fontsize=6.8, color=tc, fontweight="normal")
            ax.plot([-0.5, 4.5], [2.5, 2.5], color="#6F777D", linewidth=1.0, zorder=8, clip_on=False)
            ax.set_xlim(-0.6, 4.4)
            ax.set_ylim(-0.85, 6.4)
            ax.invert_yaxis()
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for ci, bb in enumerate(BACKBONE_ORDER):
                ax.text(ci, -0.55, BB_DISPLAY[bb], ha="center", va="bottom",
                        fontsize=6.5, color="#252525", fontweight="medium")
            # Row labels on the same axes (col 0 only)
            if mi == 0:
                for ri, cond in enumerate(CONDITION_ORDER):
                    ax.text(-0.70, ri, cond, ha="right", va="center",
                            fontsize=6.8, color="#252525")

        # -- Game label --
        bbox0 = gs[gi, 0].get_position(fig)
        mid_y = (bbox0.y0 + bbox0.y1) / 2
        mid_y += 0.040
        if gi == 0:
            mid_y += 0.015
        fig.text(-0.018, mid_y, game_display, ha="center", va="center",
                 fontsize=9, fontweight="bold", color="#252525", rotation=90)

        # -- Transposed dot plot (col 2) --
        ax_dp = fig.add_subplot(gs[gi, 2])
        ax_dp_list.append(ax_dp)
        sub = panelB_df[panelB_df["game"] == game].copy()
        sub = sub[sub["label_name"].isin(label_order)].copy()
        ax_dp.axvline(x=0, color="#7A8085", linewidth=0.6, linestyle="-", zorder=0)
        ax_dp.set_xlim(-1.2, 1.25)
        ax_dp.set_ylim(-0.8, 6.2)
        ax_dp.set_xlabel("Directional alignment", fontsize=6.5, color="#62676C", labelpad=0)
        ax_dp.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax_dp.set_xticklabels(["-1", "-.5", "0", ".5", "1"], fontsize=6.5, color="#62676C")
        ax_dp.grid(True, axis="x", alpha=0.25, color="#E6E8EB", linewidth=0.4)
        ax_dp.set_axisbelow(True)
        for s in ["top", "right"]:
            ax_dp.spines[s].set_visible(False)
        for s in ["bottom", "left"]:
            ax_dp.spines[s].set_color("#7A8085")
            ax_dp.spines[s].set_linewidth(0.4)
        ax_dp.tick_params(left=False, labelleft=False)
        ax_dp.invert_yaxis()
        # Learning: tick labels closer to ticks, xlabel closer
        if gi == 1:
            ax_dp.tick_params(pad=0)
            ax_dp.set_xlabel("Directional alignment", fontsize=6.5, color="#62676C", labelpad=-2)  # match heatmap order: LLM-flat at top

        # Separator between unprofiled (rows 0-2) and MoRE (rows 3-6)
        ax_dp.axhline(y=2.5, xmin=0, xmax=1, color="#D9D9D4",
                      linewidth=0.6, clip_on=False, zorder=0)

        for ri, cond in enumerate(CONDITION_ORDER):
            rng = np.random.default_rng(RNG_SEED + ri)
            for lab in label_order:
                cell = sub[(sub["agent_condition"] == cond) & (sub["label_name"] == lab)]
                if cell.empty:
                    continue
                vals = cell["alignment_balanced"].dropna().values
                if len(vals) == 0:
                    continue
                color = LABEL_COLORS.get(lab, "#888888")
                if len(vals) > 1:
                    jit = rng.uniform(-0.12, 0.12, size=len(vals))
                    ax_dp.scatter(vals, ri + jit, s=16, color=color, alpha=0.65,
                                  zorder=2, edgecolor="white", marker="o", linewidth=0.2)
                ax_dp.scatter(float(np.mean(vals)), ri, s=42, color=color, alpha=0.95,
                              zorder=3, edgecolor="white", linewidth=0.6, marker="o")

    # ═══ Color bars below columns + inline legend in dot plots ═══
    col0 = gs[1, 0].get_position(fig)
    col1 = gs[1, 1].get_position(fig)
    cb_h = 0.008
    cb_y = col0.y0 - 0.018

    for col_bbox, title, cmap_o, norm_o, ticks, tkl in [
        (col0, "ΔT (% budget)", cmap_dT, dT_norm,
         [-M_T/100, 0, M_T/100], [f"-{int(M_T)}", "0", f"+{int(M_T)}"]),
        (col1, "R (% budget)", cmap_R,
         mcolors.Normalize(vmin=0, vmax=M_R/100),
         [0, M_R/200, M_R/100], ["0", f"{int(M_R/2)}", f"{int(M_R)}"]),
    ]:
        cax = fig.add_axes([col_bbox.x0, cb_y, col_bbox.width * 0.65, cb_h])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_o, cmap=cmap_o),
                          cax=cax, orientation="horizontal", ticklocation="bottom")
        cb.ax.tick_params(labelsize=5.5, length=1.5, pad=0.5)
        cb.set_ticks(ticks)
        cb.set_ticklabels(tkl)
        cb.outline.set_visible(False)
        fig.text(col_bbox.x0 + col_bbox.width * 0.68, cb_y + cb_h * 0.4,
                 title, fontsize=6, color="#62676C", ha="left", va="center")

    # Inline legends inside dot plots
    from matplotlib.lines import Line2D
    for idx, (a_ax, a_game, a_lab_order) in enumerate([
        (ax_dp_list[0], "negotiation", neg_lab_order),
        (ax_dp_list[1], "learning", learn_lab_order),
    ]):
        loc = "lower left" if idx == 0 else "upper left"
        pts = []
        for lab in a_lab_order:
            clr = LABEL_COLORS.get(lab, "#888")
            pts.append(Line2D([0], [0], marker="o", color="white",
                               markerfacecolor=clr, markersize=5, label=lab))
        a_ax.legend(handles=pts, loc=loc, fontsize=5.5,
                    frameon=True, framealpha=0.85, edgecolor="#D8DCDF",
                    handletextpad=0.3, labelspacing=0.2)

    # ── Save ──
    for ext in ["pdf", "png", "svg"]:
        path = OUT_DIR / f"app_F1_revision_pathways.{ext}"
        fig.savefig(path, dpi=600 if ext == "png" else 300, bbox_inches="tight", facecolor="white")
        print(f"  Saved {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT WRITER
# ══════════════════════════════════════════════════════════════════════════════

def write_outputs(trans_df, comp_df, label_df, panelA_df, panelB_df):
    FIGDATA_DIR.mkdir(parents=True, exist_ok=True)
    trans_df.to_csv(APPENDIX_DATA / "figP_transitions.csv", index=False)
    comp_df.to_csv(APPENDIX_DATA / "figP_recipient_components.csv", index=False)
    label_df.to_csv(APPENDIX_DATA / "figP_label_alignment.csv", index=False)
    panelA_df.to_csv(APPENDIX_DATA / "figP_panelA_system_cells.csv", index=False)
    panelB_df.to_csv(APPENDIX_DATA / "figP_panelB_system_cells.csv", index=False)
    print(f"  Wrote figP_transitions.csv ({len(trans_df)} rows)")
    print(f"  Wrote figP_recipient_components.csv ({len(comp_df)} rows)")
    print(f"  Wrote figP_label_alignment.csv ({len(label_df)} rows)")
    print(f"  Wrote figP_panelA_system_cells.csv ({len(panelA_df)} rows)")
    print(f"  Wrote figP_panelB_system_cells.csv ({len(panelB_df)} rows)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Figure P: Two-Stage Revision Pathways")
    print("=" * 60)

    print("\n[1/8] Loading data...")
    data = load_all_data()
    data = filter_main_runs(data)

    print("\n[2/8] Building Negotiation P1→P2 transitions...")
    neg_trans_raw = build_negotiation_transitions(data)

    print("\n[3/8] Building Learning t→t+1 transitions...")
    learn_trans_raw = build_learning_transitions(data)

    print("\n[4/8] Computing per-transition metrics...")
    trans_df, comp_df = compute_transition_metrics(neg_trans_raw, learn_trans_raw)

    print("\n[5/8] Building pre-revision labels...")
    label_df = build_labels(trans_df, comp_df)

    print("\n[6/8] Aggregating to system cells...")
    panelA_df, panelB_df = aggregate_panel_a(trans_df, label_df)

    print("\n[7/8] Running validation...")
    issues = run_validation(trans_df, comp_df, data)
    if issues:
        print("  ⚠️  Issues found:")
        for iss in issues:
            print(f"    - {iss}")
    else:
        print("  ✅ All checks passed")

    print("\n  Writing CSV outputs...")
    write_outputs(trans_df, comp_df, label_df, panelA_df, panelB_df)

    print("\n[8/8] Drawing Figure P...")
    draw_figure(panelA_df, panelB_df)

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
