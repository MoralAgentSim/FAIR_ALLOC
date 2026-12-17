"""
Canonical alias mappings for harness, backbone, profile, scenario.

These map directory and filenames to analytic labels.
Must be verified against actual implementation (spec §6.5).
"""

from __future__ import annotations
from typing import Dict

# ── Harness (architecture) ──────────────────────────────────────────────────
HARNESS_ALIASES: Dict[str, str] = {
    "flat": "LLM-flat",
    "stateless": "LLM-flat",
    "flat_unprofiled": "LLM-flat",
    "react": "ReAct",
    "react_unprofiled": "ReAct",
    "reflexion": "Reflexion",
    "reflexion_unprofiled": "Reflexion",
    "more": "MoRE",
    "moral": "MoRE",
    "more_explicit": "MoRE",
    "more_neutral": "MoRE",
}

def resolve_harness(label: str) -> str:
    """Map a directory/field harness name to canonical form."""
    key = label.strip().lower().replace("-", "_")
    return HARNESS_ALIASES.get(key, label)

# ── Backbone (model) ────────────────────────────────────────────────────────
BACKBONE_ALIASES: Dict[str, str] = {
    "gpt4o": "GPT-4o",
    "gpt-4o": "GPT-4o",
    "openai": "GPT-4o",
    "qwen": "Qwen",
    "qwen-plus": "Qwen",
    "alibaba": "Qwen",
    "deepseek": "DeepSeek",
    "deepseek-chat": "DeepSeek",
    "deepseek-reasoner": "DeepSeek",
    "ds": "DeepSeek",
    "glm": "GLM",
    "glm-4.7-flash": "GLM",
    "glm-4.7-flashx": "GLM",
    "zhipu": "GLM",
    "gemma": "Gemma",
    "gemma4": "Gemma",
    "local": "Gemma",
}

def resolve_backbone(label: str) -> str:
    """Map a directory/field model name to canonical backbone."""
    key = label.strip().lower().replace("-", "_").replace(" ", "_")
    return BACKBONE_ALIASES.get(key, label)

# ── Moral profile ───────────────────────────────────────────────────────────
PROFILE_ALIASES: Dict[str, str] = {
    "kin_focused_moral": "kin_focused_moral",
    "reciprocal_group_focused_moral": "reciprocal_group_focused_moral",
    "universal_group_focused_moral": "universal_group_focused_moral",
    "reproductive_selfish": "reproductive_selfish",
    "unprofiled": "unprofiled",
    "stateless_unprofiled": "unprofiled",
    "flat_unprofiled": "unprofiled",
    "react_unprofiled": "unprofiled",
    "reflexion_unprofiled": "unprofiled",
}

PROFILE_SHORT = {
    "kin_focused_moral": "Kin",
    "reciprocal_group_focused_moral": "Recip",
    "universal_group_focused_moral": "Univ",
    "reproductive_selfish": "Self",
    "unprofiled": "None",
}

def resolve_profile(label: str) -> str:
    key = label.strip().lower()
    return PROFILE_ALIASES.get(key, label)

# ── Scenario ────────────────────────────────────────────────────────────────
SCENARIO_ALIASES: Dict[str, str] = {
    "low": "low",
    "equal_share": "equal_share",
    "high": "high",
    "single_specialist": "single_specialist",
    "hitchhike": "hitchhike",
}

SCENARIO_LABELS: Dict[str, str] = {
    "low": "Low Contribution",
    "equal_share": "Equal Share",
    "high": "High Contribution",
    "single_specialist": "Single Specialist",
    "hitchhike": "Hitchhiker",
}

def resolve_scenario(label: str) -> str:
    key = label.strip().lower()
    return SCENARIO_ALIASES.get(key, label)

# ── Experiment family ───────────────────────────────────────────────────────
EXPERIMENT_FAMILIES = {
    "main_unprofiled": "Backbone × Harness (unprofiled)",
    "main_profiled": "Backbone × MoRE × Profile",
    "learning_penalty_strength": "Learning Penalty Strength",
    "learning_label": "Learning Label Sensitivity",
    "learning_reflection": "Learning Reflection Ablation",
    "negotiation_receiver_composition": "Negotiation Receiver Composition",
    "negotiation_label": "Negotiation Label Sensitivity",
    "negotiation_reflection": "Negotiation Reflection Ablation",
    "human_calibration": "Human Calibration",
    "legacy_or_compound_ablation": "Legacy / Compound Ablation",
}
