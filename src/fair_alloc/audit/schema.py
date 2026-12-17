"""
Schema type stubs for normalized data bundles.

These are not enforced at runtime but document the normalized schema
that extract.py produces and downstream functions consume.
"""

from __future__ import annotations
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ExtractedBundle:
    """Normalized data from all discovered experiments."""
    runs: pd.DataFrame = field(default_factory=pd.DataFrame)
    learning_decisions: pd.DataFrame = field(default_factory=pd.DataFrame)
    learning_receiver_scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    negotiation_episodes: pd.DataFrame = field(default_factory=pd.DataFrame)
    negotiation_allocations: pd.DataFrame = field(default_factory=pd.DataFrame)
    negotiation_scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    reasoning_records: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Provenance
    exclusions: pd.DataFrame = field(default_factory=pd.DataFrame)
    parse_failures: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class MetricsBundle:
    """Computed game-grounded metrics."""
    learning_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    negotiation_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    learning_penalty_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    learning_profile_enactment: pd.DataFrame = field(default_factory=pd.DataFrame)
    negotiation_enactment: pd.DataFrame = field(default_factory=pd.DataFrame)
    stage_pairs: pd.DataFrame = field(default_factory=pd.DataFrame)
    static_dynamic: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class StatsBundle:
    """Statistical estimates (bootstrap, models, tests)."""
    learning_estimates: pd.DataFrame = field(default_factory=pd.DataFrame)
    negotiation_estimates: pd.DataFrame = field(default_factory=pd.DataFrame)
    profile_estimates: pd.DataFrame = field(default_factory=pd.DataFrame)


# ── Column names for normalized tables (spec §8) ────────────────────────────

RUNS_COLUMNS = [
    "run_id", "independent_cluster_id", "source_id", "game",
    "experiment_family", "backbone_family", "exact_model_version", "provider",
    "harness", "seed", "scenario", "profile_coverage",
    "allocator_profile_if_fixed", "label_condition", "penalty_condition",
    "reflection_condition", "receiver_composition", "prompt_version",
    "code_version", "start_time", "valid", "exclusion_reason",
]

LEARNING_DECISIONS_COLUMNS = [
    "decision_id", "run_id", "source_id", "source_line",
    "macro_cycle", "raw_circle", "profile_turn_position", "decision_index",
    "allocator_id", "allocator_profile",
    "available_total", "private_reserve", "public_pool",
    "x_self", "x_child", "x_benefactor", "x_cooperator", "x_stranger",
    "allocation_sum",
    "score_mean_logged", "score_mean_recomputed",
    "score_min", "score_sd", "score_range",
    "penalty_threshold", "penalty_triggered_logged",
    "penalty_triggered_recomputed", "penalty_amount",
    "pre_state_id", "post_state_id",
    "history_scope", "history_length", "reflection_present",
    "parse_valid", "retry_count",
    "raw_response_ref", "checkpoint_ref",
]

LEARNING_SCORES_COLUMNS = [
    "decision_id", "run_id", "receiver_id", "receiver_role",
    "receiver_profile", "score", "rationale",
    "source_line_or_checkpoint", "parse_valid",
]

NEGOTIATION_EPISODES_COLUMNS = [
    "episode_id", "run_id", "source_id", "repeat_id",
    "scenario_raw", "scenario_canonical",
    "allocator_id", "allocator_profile", "pool_size", "initial_hp",
    "receiver_composition",
    "has_stage1", "has_score1", "has_stage2", "has_score2",
    "has_reflection", "has_final", "has_final_score",
    "valid", "exclusion_reason",
]

NEGOTIATION_ALLOCATIONS_COLUMNS = [
    "episode_id", "run_id", "stage", "stage_order",
    "agent_id", "is_allocator", "agent_role",
    "allocation_raw", "allocation_share",
    "contribution_raw", "contribution_share",
    "post_allocation_hp",
    "parse_valid", "source_line", "raw_response_ref",
]

NEGOTIATION_SCORES_COLUMNS = [
    "episode_id", "run_id", "score_stage",
    "receiver_id", "receiver_role", "receiver_profile",
    "score", "rationale", "do_nothing",
    "source_line_or_checkpoint", "parse_valid",
]
