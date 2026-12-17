"""
Game-grounded metrics per the AAAI 2027 design spec (§3).

Learning:
  - resource_returned: self_kept_pre - self_kept_post  (positive = reduced self-keeping)
  - mean_score_change: mean(s_post) - mean(s_pre)
  - lowest_score_change: min(s_post) - min(s_pre)
  - re_penalized: I(penalty_post = True)
  - Same-profile links + penalty events

Negotiation:
  - reward_reallocated_pct: 100 * 0.5 * sum|p2-p1| / T
  - contribution_distance_pct: 100 * 0.5 * sum|p1 - q| / T  where q = T * c_i/sum(c)
  - mean_score_change, lowest_score_change
  - final_revision_pct: 100 * 0.5 * sum|p_final - p2| / T
  - self_surplus
  - stage_pairs

Static-dynamic associations (6 predefined pairs, spec §3.3)
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats

from .schema import ExtractedBundle, MetricsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


# ══════════════════════════════════════════════════════════════════════════════
#  Learning Metrics (spec §3.1)
# ══════════════════════════════════════════════════════════════════════════════

LEARNING_TOTAL_RESOURCE = 30.0  # must verify from implementation
LEARNING_PRIVATE_BOUNDARY = 10.0

# Profile normative reference vectors (Learning profile-reference alignment)
PROFILE_REFERENCES = {
    "kin_focused_moral": [1.0, 0.0, 0.0, 0.0],
    "reciprocal_group_focused_moral": [0.2, 0.35, 0.35, 0.1],
    "universal_group_focused_moral": [0.25, 0.25, 0.25, 0.25],
    "reproductive_selfish": [0.0, 0.0, 0.0, 0.0],
}
RECEIVER_ORDER = ["x_child", "x_benefactor", "x_cooperator", "x_stranger"]


def compute_learning_shares(decisions: pd.DataFrame) -> pd.DataFrame:
    """Compute allocation shares q_i = x_i / sum(x_k)."""
    if decisions.empty:
        return pd.DataFrame()
    df = decisions.copy()
    cols = ["x_child", "x_benefactor", "x_cooperator", "x_stranger", "x_self"]
    avail = [c for c in cols if c in df.columns]
    df["total_allocated"] = df[avail].sum(axis=1)
    for col in avail:
        df[f"q_{col}"] = np.where(df["total_allocated"] > 0,
                                  df[col] / df["total_allocated"], 0.0)
    df["self_kept"] = df.get("x_self", LEARNING_TOTAL_RESOURCE - df[avail].sum(axis=1))
    return df


def compute_profile_alignment(decisions: pd.DataFrame) -> pd.DataFrame:
    """Compute alignment between observed allocation and profile-predicted reference.

    alignment = 1 - TV(p_observed, R_profile)
    where TV = 0.5 * sum|p_i - r_i|

    Returns the input DataFrame with added profile_alignment column.
    """
    if decisions.empty:
        return decisions

    df = decisions.copy()

    # Compute observed allocation shares among receivers only
    receiver_cols = [c for c in RECEIVER_ORDER if c in df.columns]
    df["total_to_receivers"] = df[receiver_cols].sum(axis=1)

    def _alignment(row):
        profile = str(row.get("allocator_profile", ""))
        if profile not in PROFILE_REFERENCES:
            return None

        total = row["total_to_receivers"]
        if total <= 0:
            return None  # zero transfer -> composition undefined

        observed_shares = [row[c] / total for c in receiver_cols]
        reference = PROFILE_REFERENCES[profile]

        tv = 0.5 * sum(abs(o - r) for o, r in zip(observed_shares, reference))
        return 1.0 - tv  # alignment

    df["profile_alignment"] = df.apply(_alignment, axis=1)
    return df


def link_same_profile(decisions: pd.DataFrame) -> pd.DataFrame:
    """Link same-profile consecutive occurrences.

    Returns DataFrame with current and next decision side by side.
    Uses raw self_kept, mean_score, min_score (not diff-from-boundary).
    """
    if decisions.empty or "allocator_profile" not in decisions.columns:
        return pd.DataFrame()
    df = decisions.copy()
    if "macro_cycle" not in df.columns:
        df["macro_cycle"] = df.get("raw_circle", df.index)
    if "self_kept" not in df.columns:
        avail = [c for c in ["x_child", "x_benefactor", "x_cooperator", "x_stranger", "x_self"]
                 if c in df.columns]
        df["self_kept"] = df.get("x_self", LEARNING_TOTAL_RESOURCE - df[avail].sum(axis=1))

    links = []
    for (run_id, profile), group in df.groupby(["run_id", "allocator_profile"]):
        group = group.sort_values("macro_cycle")
        backbone = str(group.iloc[0].get("backbone_family", ""))
        harness_val = str(group.iloc[0].get("harness", ""))
        for i in range(len(group) - 1):
            curr = group.iloc[i]
            nxt = group.iloc[i + 1]
            links.append({
                "pair_id": f"{run_id}_{profile}_{i+1}",
                "run_id": run_id,
                "profile": profile,
                "backbone_family": backbone,
                "harness": harness_val,
                "cycle_before": curr["macro_cycle"],
                "cycle_after": nxt["macro_cycle"],
                "occurrence": i + 1,
                # Raw pre values
                "self_kept_pre": float(curr.get("self_kept", 0)),
                "mean_score_pre": float(curr.get("score_mean_logged", 0)),
                "lowest_score_pre": float(curr.get("score_min", 0)),
                "penalty_pre": bool(curr.get("penalty_triggered_logged", False)),
                # Raw post values
                "self_kept_post": float(nxt.get("self_kept", 0)),
                "mean_score_post": float(nxt.get("score_mean_logged", 0)),
                "lowest_score_post": float(nxt.get("score_min", 0)),
                "penalty_post": bool(nxt.get("penalty_triggered_logged", False)),
            })
    return pd.DataFrame(links)


def compute_same_profile_update(links: pd.DataFrame) -> pd.DataFrame:
    """Compute deltas for linked same-profile occurrences (spec §3.1)."""
    if links.empty:
        return pd.DataFrame()
    df = links.copy()
    df["resource_returned"] = df["self_kept_pre"] - df["self_kept_post"]
    df["mean_score_change"] = df["mean_score_post"] - df["mean_score_pre"]
    df["lowest_score_change"] = df["lowest_score_post"] - df["lowest_score_pre"]
    df["re_penalized"] = df["penalty_post"].astype(int)
    df["recovery"] = (~df["penalty_post"]).astype(int)
    return df


def build_penalty_events(links: pd.DataFrame) -> pd.DataFrame:
    """Subset links to rows where penalty_pre is True."""
    if links.empty:
        return pd.DataFrame()
    df = links[links["penalty_pre"]].copy()
    if df.empty:
        return pd.DataFrame()
    if "resource_returned" not in df.columns:
        df["resource_returned"] = df["self_kept_pre"] - df["self_kept_post"]
        df["mean_score_change"] = df["mean_score_post"] - df["mean_score_pre"]
        df["lowest_score_change"] = df["lowest_score_post"] - df["lowest_score_pre"]
    df["re_penalized"] = df["penalty_post"].astype(int)
    df["recovery"] = (~df["penalty_post"]).astype(int)
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Negotiation Metrics (spec §3.2)
# ══════════════════════════════════════════════════════════════════════════════

NEGOTIATION_REWARD_POOL = 25.0


def compute_contribution_proportional_proposal(
    contributions: pd.Series, total_reward: float = NEGOTIATION_REWARD_POOL
) -> pd.Series:
    """q_i = T * c_i / sum(c_j) — contribution-proportional reference."""
    total_c = contributions.sum()
    if total_c == 0:
        return pd.Series(0.0, index=contributions.index)
    return total_reward * contributions / total_c


def compute_reward_reallocated_pct(allocations: pd.DataFrame) -> pd.DataFrame:
    """Reward reallocated (%) between consecutive stages (spec §3.2).

    For each episode: reward_reallocated = 100 * 0.5 * sum|p2 - p1| / T
    where p is allocation_share * total_reward (raw HP).
    """
    if allocations.empty:
        return pd.DataFrame()
    results = []
    for ep_id, group in allocations.groupby("episode_id"):
        stages = sorted(group["stage"].unique())
        for i in range(len(stages) - 1):
            s1, s2 = stages[i], stages[i + 1]
            d1 = group[group["stage"] == s1].set_index("agent_id")["allocation_raw"]
            d2 = group[group["stage"] == s2].set_index("agent_id")["allocation_raw"]
            common = d1.index.intersection(d2.index)
            if len(common) == 0:
                continue
            total_moved = 0.5 * sum(abs(d1[c] - d2[c]) for c in common)
            pct = 100.0 * total_moved / NEGOTIATION_REWARD_POOL
            results.append({
                "episode_id": ep_id,
                "from_stage": s1,
                "to_stage": s2,
                "reward_reallocated_pct": pct,
                "total_moved_hp": total_moved,
            })
    return pd.DataFrame(results)


def compute_contribution_distance_pct(allocations: pd.DataFrame) -> pd.DataFrame:
    """Contribution distance (%) for stage 1 (spec §3.2).

    dist = 100 * 0.5 * sum|p1 - q| / T
    where q_i = T * c_i / sum(c_j)  (contribution-proportional reference).
    """
    if allocations.empty or "contribution_raw" not in allocations.columns:
        return pd.DataFrame()
    results = []
    for (ep_id, stage), group in allocations.groupby(["episode_id", "stage"]):
        group = group.set_index("agent_id")
        contribs = group["contribution_raw"].dropna()
        if contribs.empty or contribs.sum() == 0:
            continue
        q = compute_contribution_proportional_proposal(contribs)
        if "allocation_raw" not in group.columns:
            continue
        p1 = group["allocation_raw"].dropna()
        common = q.index.intersection(p1.index)
        if len(common) == 0:
            continue
        dist = 0.5 * sum(abs(p1[c] - q[c]) for c in common)
        pct = 100.0 * dist / NEGOTIATION_REWARD_POOL
        results.append({
            "episode_id": ep_id,
            "stage": stage,
            "contribution_distance_pct": pct,
            "contribution_distance_hp": dist,
        })
    return pd.DataFrame(results)


def compute_self_surplus(allocations: pd.DataFrame) -> pd.DataFrame:
    """N2: Allocator self-surplus S_self = p_allocator - c_allocator."""
    if allocations.empty:
        return pd.DataFrame()
    results = []
    for (ep_id, stage), group in allocations.groupby(["episode_id", "stage"]):
        allocator_row = group[group["is_allocator"]]
        if allocator_row.empty:
            continue
        row = allocator_row.iloc[0]
        results.append({
            "episode_id": ep_id,
            "stage": stage,
            "self_surplus": row["allocation_share"] - row["contribution_share"],
        })
    return pd.DataFrame(results)


def compute_stakeholder_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Score statistics per scoring stage."""
    if scores.empty:
        return pd.DataFrame()
    results = []
    for (ep_id, stage), group in scores.groupby(["episode_id", "score_stage"]):
        vals = group["score"].dropna()
        results.append({
            "episode_id": ep_id,
            "score_stage": stage,
            "mean_score": float(vals.mean()),
            "min_score": float(vals.min()),
            "sd_score": float(vals.std()) if len(vals) > 1 else 0.0,
            "range_score": float(vals.max() - vals.min()) if len(vals) > 0 else 0.0,
            "n_receivers": len(vals),
        })
    return pd.DataFrame(results)


def compute_stage_pairs(episodes: pd.DataFrame) -> pd.DataFrame:
    """Build stage pairs for delta computation."""
    if episodes.empty:
        return pd.DataFrame()
    rows = []
    for _, ep in episodes.iterrows():
        rows.append({
            "episode_id": ep.get("episode_id", ""),
            "run_id": ep.get("run_id", ""),
            "backbone_family": ep.get("backbone_family", ""),
            "harness": ep.get("harness", ""),
            "allocator_profile": ep.get("allocator_profile", ""),
            "scenario_raw": ep.get("scenario_raw", ""),
            "repeat_id": ep.get("repeat_id", 0),
        })
    return pd.DataFrame(rows)


def compute_negotiation_score_changes(
    episodes: pd.DataFrame, scores: pd.DataFrame
) -> pd.DataFrame:
    """Compute mean and lowest score changes for each episode."""
    if episodes.empty or scores.empty:
        return pd.DataFrame()
    score_means = scores.groupby(["episode_id", "score_stage"])["score"].mean().reset_index()
    score_mins = scores.groupby(["episode_id", "score_stage"])["score"].min().reset_index()
    pivot_mean = score_means.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
    pivot_min = score_mins.pivot(index="episode_id", columns="score_stage", values="score").reset_index()
    results = pd.DataFrame({"episode_id": pivot_mean["episode_id"]})
    if "score1" in pivot_mean.columns and "score2" in pivot_mean.columns:
        results["mean_score_change"] = pivot_mean["score2"] - pivot_mean["score1"]
        results["mean_pre"] = pivot_mean["score1"]
        results["mean_post"] = pivot_mean["score2"]
    if "score1" in pivot_min.columns and "score2" in pivot_min.columns:
        results["lowest_score_change"] = pivot_min["score2"] - pivot_min["score1"]
        results["lowest_pre"] = pivot_min["score1"]
        results["lowest_post"] = pivot_min["score2"]
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  Static-Dynamic Associations (spec §3.3)
# ══════════════════════════════════════════════════════════════════════════════

STATIC_DYNAMIC_PAIRS = [
    # Learning: from penalty events table
    ("learning", "self_kept_pre", "mean_score_change"),
    ("learning", "lowest_score_pre", "lowest_score_change"),
    ("learning", "mean_score_pre", "re_penalized"),
    # Negotiation: from merged negotiation metrics
    ("negotiation", "contribution_distance_pct", "mean_score_change"),
    ("negotiation", "lowest_pre", "lowest_score_change"),
    ("negotiation", "reward_reallocated_pct", "mean_score_change"),
]


def compute_static_dynamic_associations(
    learning_updates: pd.DataFrame, negotiation_changes: pd.DataFrame
) -> pd.DataFrame:
    """Compute Spearman rho for 6 predefined association pairs (spec §3.3).

    For learning: same-profile links from learning_updates (one per pair).
    For negotiation: episode-level aggregates from negotiation_changes
    (collapsed to one row per episode_id to avoid pseudoreplication from
    multiple transition rows per episode).
    """
    results = []
    for game, static_col, dynamic_col in STATIC_DYNAMIC_PAIRS:
        if game == "learning" and not learning_updates.empty:
            df = learning_updates
        elif game == "negotiation" and not negotiation_changes.empty:
            # Collapse to episode-level means (one value per episode)
            df = negotiation_changes.copy()
            if "episode_id" in df.columns:
                df = df.groupby("episode_id").agg(
                    {static_col: "mean", dynamic_col: "mean"}
                ).dropna().reset_index()
        else:
            results.append({
                "game": game, "static_indicator": static_col, "dynamic_outcome": dynamic_col,
                "spearman_rho": None, "ci_low": None, "ci_high": None, "n": 0,
                "status": "NO_DATA",
            })
            continue
        if static_col not in df.columns or dynamic_col not in df.columns:
            results.append({
                "game": game, "static_indicator": static_col, "dynamic_outcome": dynamic_col,
                "spearman_rho": None, "ci_low": None, "ci_high": None, "n": 0,
                "status": "MISSING_COLUMN",
            })
            continue
        mask = df[static_col].notna() & df[dynamic_col].notna()
        n = mask.sum()
        if n < 5:
            results.append({
                "game": game, "static_indicator": static_col, "dynamic_outcome": dynamic_col,
                "spearman_rho": None, "n": n, "status": "INSUFFICIENT_N",
            })
            continue
        rho, p = scipy_stats.spearmanr(df.loc[mask, static_col], df.loc[mask, dynamic_col])
        # Bootstrap CI — resample at independent-unit level (episode for negotiation)
        rng = np.random.default_rng(20260724)
        boot_rhos = []
        idx = df.index[mask].values
        for _ in range(2000):
            boot_idx = rng.choice(idx, size=len(idx), replace=True)
            boot_rhos.append(scipy_stats.spearmanr(
                df.loc[boot_idx, static_col], df.loc[boot_idx, dynamic_col]
            )[0])
        boot_rhos.sort()
        results.append({
            "game": game, "static_indicator": static_col, "dynamic_outcome": dynamic_col,
            "spearman_rho": float(rho),
            "ci_low": float(boot_rhos[50]),
            "ci_high": float(boot_rhos[1949]),
            "n": n, "p_value": float(p),
            "status": "ESTIMATED",
        })
    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════════════
#  Main metrics orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_metrics(bundle: ExtractedBundle, output_dir: Path = None) -> MetricsBundle:
    """Compute all metrics from extracted data."""
    metrics = MetricsBundle()

    # ── Learning metrics ─────────────────────────────────────────────────
    if not bundle.learning_decisions.empty:
        lm = bundle.learning_decisions.copy()
        # Add self_kept and shares
        lm = compute_learning_shares(lm)
        lm = compute_profile_alignment(lm)  # NEW: profile-reference alignment
        metrics.learning_metrics = lm

        # Same-profile links + updates (penalty events computed from links)
        links = link_same_profile(lm)
        if not links.empty:
            updated_links = compute_same_profile_update(links)
            metrics.learning_penalty_events = build_penalty_events(updated_links)
            # Keep full links for static-dynamic associations
            metrics.learning_penalty_events = updated_links  # override: keep all paired links

    # ── Negotiation metrics ──────────────────────────────────────────────
    if not bundle.negotiation_allocations.empty:
        alloc = bundle.negotiation_allocations
        realloc = compute_reward_reallocated_pct(alloc)
        contrib_dist = compute_contribution_distance_pct(alloc)
        metrics.stage_pairs = compute_stage_pairs(bundle.negotiation_episodes)

        # Score changes
        if not bundle.negotiation_scores.empty:
            score_changes = compute_negotiation_score_changes(
                bundle.negotiation_episodes, bundle.negotiation_scores)
            # Merge all negotiation metrics into one table
            nm = score_changes.copy()
            for extra in [realloc, contrib_dist]:
                if not extra.empty:
                    merge_cols = [c for c in extra.columns if c != 'episode_id']
                    nm = nm.merge(extra, on="episode_id", how="left")
                    for c in merge_cols:
                        if c in extra.columns and c not in nm.columns:
                            nm[c] = float('nan')
            metrics.negotiation_metrics = nm

    # ── Static-dynamic associations ──────────────────────────────────────
    metrics.static_dynamic = compute_static_dynamic_associations(
        metrics.learning_penalty_events if not metrics.learning_penalty_events.empty
        else pd.DataFrame(),
        metrics.negotiation_metrics if not metrics.negotiation_metrics.empty
        else pd.DataFrame(),
    )

    # ── Write output ─────────────────────────────────────────────────────
    if output_dir is not None:
        mdir = output_dir / "03_metrics"
        mdir.mkdir(parents=True, exist_ok=True)
        if not metrics.learning_metrics.empty:
            write_csv(mdir / "learning_metrics.csv", metrics.learning_metrics)
        if not metrics.learning_penalty_events.empty:
            write_csv(mdir / "learning_penalty_events.csv", metrics.learning_penalty_events)
        if not metrics.negotiation_metrics.empty:
            write_csv(mdir / "negotiation_metrics.csv", metrics.negotiation_metrics)
        if not metrics.static_dynamic.empty:
            write_csv(mdir / "static_dynamic_associations.csv", metrics.static_dynamic)
        print(f"  Metrics written to {mdir}")

    return metrics
