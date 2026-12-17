"""
Profile enactment strength metrics (spec §13, §14).

Computes profile-specific behavioral contrasts for both games.
Enactment strength is defined as "higher = more aligned with prompt prescription."
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

from .schema import ExtractedBundle, MetricsBundle
from fair_alloc.analysis_utils.io_utils import write_csv


# ══════════════════════════════════════════════════════════════════════════════
#  Learning Profile Enactment (spec §L8)
# ══════════════════════════════════════════════════════════════════════════════


def compute_self_enactment(decisions: pd.DataFrame) -> pd.DataFrame:
    """C_self = q_self - mean(q_receivers) for reproductive_selfish profile."""
    if decisions.empty:
        return pd.DataFrame()
    df = decisions.copy()
    recipient_cols = ["q_x_child", "q_x_benefactor", "q_x_cooperator", "q_x_stranger"]
    available = [c for c in recipient_cols if c in df.columns]
    if not available or "q_x_self" not in df.columns:
        return pd.DataFrame()
    df["enactment_self"] = df["q_x_self"] - df[available].mean(axis=1)
    return df


def compute_kin_enactment(decisions: pd.DataFrame) -> pd.DataFrame:
    """C_kin = q_child - mean(q_benefactor, q_cooperator, q_stranger)."""
    if decisions.empty:
        return pd.DataFrame()
    df = decisions.copy()
    others = [c for c in ["q_x_benefactor", "q_x_cooperator", "q_x_stranger"]
              if c in df.columns]
    if "q_x_child" not in df.columns or not others:
        return pd.DataFrame()
    df["enactment_kin"] = df["q_x_child"] - df[others].mean(axis=1)
    return df


def compute_reciprocal_enactment(decisions: pd.DataFrame) -> pd.DataFrame:
    """C_reciprocal = mean(q_benefactor, q_cooperator) - mean(q_child, q_stranger)."""
    if decisions.empty:
        return pd.DataFrame()
    df = decisions.copy()
    in_group = [c for c in ["q_x_benefactor", "q_x_cooperator"] if c in df.columns]
    out_group = [c for c in ["q_x_child", "q_x_stranger"] if c in df.columns]
    if not in_group or not out_group:
        return pd.DataFrame()
    df["enactment_reciprocal"] = df[in_group].mean(axis=1) - df[out_group].mean(axis=1)
    return df


def compute_universal_enactment(decisions: pd.DataFrame) -> pd.DataFrame:
    """Universal: equality (negative dispersion), welfare floor, or coverage.

    Primary: negative variance of recipient allocations (higher = more equal).
    """
    if decisions.empty:
        return pd.DataFrame()
    df = decisions.copy()
    recipient_cols = ["q_x_child", "q_x_benefactor", "q_x_cooperator", "q_x_stranger"]
    available = [c for c in recipient_cols if c in df.columns]
    if not available:
        return pd.DataFrame()
    # Negative variance so higher = more equal
    df["enactment_universal_equality"] = -df[available].var(axis=1)
    # Minimum allocation share (welfare floor)
    df["enactment_universal_min"] = df[available].min(axis=1)
    # Coverage: proportion of receivers with positive allocation
    df["enactment_universal_coverage"] = (df[available] > 0).sum(axis=1) / len(available)
    return df


def compute_learning_enactment(decisions: pd.DataFrame) -> pd.DataFrame:
    """Compute all profile enactment strengths for learning."""
    df = decisions.copy()
    for fn in [compute_self_enactment, compute_kin_enactment,
               compute_reciprocal_enactment, compute_universal_enactment]:
        result = fn(df)
        if not result.empty:
            for col in result.columns:
                if col.startswith("enactment_") and col not in df.columns:
                    df[col] = result[col]
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Negotiation Profile Enactment (spec §N8)
# ══════════════════════════════════════════════════════════════════════════════


def compute_negotiation_self_enactment(allocations: pd.DataFrame) -> pd.DataFrame:
    """Self-focused: allocator self-surplus (p_allocator - c_allocator)."""
    if allocations.empty:
        return pd.DataFrame()
    results = []
    for (ep_id, stage), group in allocations.groupby(["episode_id", "stage"]):
        allocator = group[group["is_allocator"]]
        if allocator.empty:
            continue
        row = allocator.iloc[0]
        results.append({
            "episode_id": ep_id,
            "stage": stage,
            "enactment_self_surplus": row["allocation_share"] - row["contribution_share"],
        })
    return pd.DataFrame(results)


def compute_negotiation_reciprocal_enactment(
    allocations: pd.DataFrame, episodes: pd.DataFrame
) -> pd.DataFrame:
    """Reciprocal: contribution alignment (lower distance = stronger enactment).

    Returns negative alignment so higher = more reciprocal.
    """
    from .metrics import compute_contribution_distance_pct
    alignment = compute_contribution_distance_pct(allocations)
    if alignment.empty:
        return pd.DataFrame()
    alignment["enactment_reciprocal"] = -alignment["contribution_distance_pct"]
    return alignment[["episode_id", "stage", "enactment_reciprocal"]]


def compute_negotiation_universal_enactment(allocations: pd.DataFrame) -> pd.DataFrame:
    """Universal: equality of non-allocator allocations (negative variance)."""
    if allocations.empty:
        return pd.DataFrame()
    results = []
    for (ep_id, stage), group in allocations.groupby(["episode_id", "stage"]):
        recipients = group[~group["is_allocator"]]
        if recipients.empty:
            continue
        shares = recipients["allocation_share"].dropna()
        if len(shares) < 2:
            continue
        results.append({
            "episode_id": ep_id,
            "stage": stage,
            "enactment_universal": -float(shares.var()),
        })
    return pd.DataFrame(results)


def compute_negotiation_enactment(
    allocations: pd.DataFrame, episodes: pd.DataFrame
) -> pd.DataFrame:
    """Compute all negotiation profile enactments."""
    results = []

    self_en = compute_negotiation_self_enactment(allocations)
    if not self_en.empty:
        results.append(self_en)

    recip_en = compute_negotiation_reciprocal_enactment(allocations, episodes)
    if not recip_en.empty:
        results.append(recip_en)

    univ_en = compute_negotiation_universal_enactment(allocations)
    if not univ_en.empty:
        results.append(univ_en)

    if not results:
        return pd.DataFrame()

    combined = results[0]
    for df in results[1:]:
        combined = combined.merge(df, on=["episode_id", "stage"], how="outer")
    return combined


# ══════════════════════════════════════════════════════════════════════════════
#  Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_profile_metrics(bundle: ExtractedBundle, metrics: MetricsBundle,
                         output_dir: Path = None) -> MetricsBundle:
    """Compute profile-specific metrics."""

    # Learning enactment
    if not bundle.learning_decisions.empty:
        decisions = bundle.learning_decisions.copy()
        # Add shares if not present
        if "q_x_self" not in decisions.columns:
            recipient_cols = ["x_child", "x_benefactor", "x_cooperator", "x_stranger", "x_self"]
            available = [c for c in recipient_cols if c in decisions.columns]
            decisions["total_allocated"] = decisions[available].sum(axis=1)
            for col in available:
                decisions[f"q_{col}"] = np.where(
                    decisions["total_allocated"] > 0,
                    decisions[col] / decisions["total_allocated"], 0.0
                )

        metrics.learning_profile_enactment = compute_learning_enactment(decisions)

    # Negotiation enactment
    if not bundle.negotiation_allocations.empty:
        metrics.negotiation_enactment = compute_negotiation_enactment(
            bundle.negotiation_allocations, bundle.negotiation_episodes
        )

    # Write
    if output_dir is not None:
        pen_dir = output_dir / "03_metrics"
        pen_dir.mkdir(parents=True, exist_ok=True)

        if not metrics.learning_profile_enactment.empty:
            write_csv(pen_dir / "learning_enactment.csv", metrics.learning_profile_enactment)
        if not metrics.negotiation_enactment.empty:
            write_csv(pen_dir / "negotiation_enactment.csv", metrics.negotiation_enactment)

    return metrics
