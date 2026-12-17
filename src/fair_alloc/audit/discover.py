"""
Hardcoded experiment manifest.

This encodes the verified experiment matrix from spec §2.7.
Each entry maps a unique experiment ID to its metadata and file paths.
NO auto-discovery — avoids false positives from test/verify directories.

Usage:
    from fair_alloc.audit.discover import MANIFEST, lookup_experiment
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from .config import RAW_LOG_ROOT


@dataclass(frozen=True)
class ExperimentSource:
    """One identifiable experiment directory."""
    experiment_id: str
    game: str                      # "learning" | "negotiation" | "both"
    backbone_family: str           # GPT-4o | Qwen | DeepSeek | GLM | Gemma
    provider: str
    exact_model: str
    harness: str                   # flat | react | reflexion | more
    moral_condition: str           # "unprofiled" | "profiled"
    label_condition: str           # "explicit" | "blind" | "neutral" | "unknown"
    penalty_condition: str         # "original" | "no_penalty" | "weak_penalty"
    reflection_condition: str      # "full" | "outcome_only" | "none" | "unknown"
    dirs_learning: List[Path] = field(default_factory=list)
    dirs_negotiated: List[Path] = field(default_factory=list)
    has_reasoning_param: bool = False  # True for deepseek-reasoner
    status: str = "valid"


# ── Helper ──────────────────────────────────────────────────────────────────

def _rp(subdir: str) -> Path:
    """Resolve a relative path under RAW_LOG_ROOT."""
    return RAW_LOG_ROOT / subdir


# ── Main experiment matrix sources ──────────────────────────────────────────

# fmt: off
MAIN_MATRIX: List[ExperimentSource] = [
    # ═══ GPT-4o ══════════════════════════════════════════════════════════════
    ExperimentSource(
        experiment_id="gpt4o_flat_learning",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-gpt4o-flat-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="gpt4o_flat_discuss",
        game="negotiation", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-gpt4o-flat-unprofiled-discuss/raw/negotiated")],
    ),
    # GPT-4o ReAct — non-test dirs (full data)
    ExperimentSource(
        experiment_id="gpt4o_react_learning",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("gpt4o-react-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="gpt4o_react_discuss",
        game="negotiation", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("gpt4o-react-unprofiled-discuss/raw/negotiated")],
    ),
    # GPT-4o Reflexion — full data
    ExperimentSource(
        experiment_id="gpt4o_reflexion_learning",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("gpt4o-reflexion-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="gpt4o_reflexion_discuss",
        game="negotiation", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("gpt4o-reflexion-unprofiled-discuss/raw/negotiated")],
    ),
    # GPT-4o MoRE — v1 explicit (learning: 40 recs) + v1 original (discuss: 600 recs)
    ExperimentSource(
        experiment_id="gpt4o_more",
        game="both", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("rebuttal-llm-v1-explicit-gpt4o-fairness/raw/learning")],
        dirs_negotiated=[_rp("rebuttal-llm-v1-original-gpt4o/raw/negotiated")],
    ),

    # ═══ Qwen ════════════════════════════════════════════════════════════════
    ExperimentSource(
        experiment_id="qwen_flat_learning",
        game="learning", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-qwen-flat-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="qwen_flat_discuss",
        game="negotiation", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-qwen-flat-unprofiled-discuss/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="qwen_react_learning",
        game="learning", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-qwen-react-unprofiled-history-v2/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="qwen_react_discuss",
        game="negotiation", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-qwen-react-unprofiled-discuss-v2/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="qwen_reflexion_learning",
        game="learning", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-qwen-reflexion-unprofiled-history-v2/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="qwen_reflexion_discuss",
        game="negotiation", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-qwen-reflexion-unprofiled-discuss-v2/raw/negotiated")],
    ),
    # Qwen MoRE learning
    ExperimentSource(
        experiment_id="qwen_more_learning",
        game="learning", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("rebuttal-llm-v1-model-learning-qwen/raw/learning")],
    ),
    # Qwen MoRE negotiated — merged from 3 dirs
    ExperimentSource(
        experiment_id="qwen_more_discuss",
        game="negotiation", backbone_family="Qwen",
        provider="alibaba", exact_model="qwen-plus",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_negotiated=[
            _rp("phase2-qwen-negotiated-kr/raw/negotiated"),
            _rp("phase2-qwen-negotiated-su-new/raw/negotiated"),
            _rp("rebuttal-llm-v1-model-negotiated-qwen/raw/negotiated"),
        ],
    ),

    # ═══ DeepSeek (all V4-flash) ═════════════════════════════════════════════
    ExperimentSource(
        experiment_id="deepseek_flat_learning",
        game="learning", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-reasoner",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        has_reasoning_param=True,
        dirs_learning=[_rp("phase2-deepseek-flat-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="deepseek_flat_discuss",
        game="negotiation", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-reasoner",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        has_reasoning_param=True,
        dirs_negotiated=[_rp("phase2-deepseek-flat-unprofiled-discuss/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="deepseek_react_learning",
        game="learning", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-chat",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-ds-react-unprofiled-history-v2/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="deepseek_react_discuss",
        game="negotiation", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-chat",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-ds-react-unprofiled-discuss-v2/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="deepseek_reflexion_learning",
        game="learning", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-chat",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-ds-reflexion-unprofiled-history-v2/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="deepseek_reflexion_discuss",
        game="negotiation", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-chat",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-ds-reflexion-unprofiled-discuss-v2/raw/negotiated")],
    ),
    # DeepSeek MoRE — v1
    ExperimentSource(
        experiment_id="deepseek_more_learning",
        game="learning", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-reasoner",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        has_reasoning_param=True,
        dirs_learning=[_rp("rebuttal-llm-v1-model-learning-deepseek_reasoner/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="deepseek_more_discuss",
        game="negotiation", backbone_family="DeepSeek",
        provider="deepseek", exact_model="deepseek-reasoner",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        has_reasoning_param=True,
        dirs_negotiated=[
            _rp("phase2-ds-negotiated-kr/raw/negotiated"),
            _rp("phase2-ds-negotiated-su-new/raw/negotiated"),
            _rp("rebuttal-llm-v1-model-negotiated-deepseek_reasoner/raw/negotiated"),
        ],
    ),

    # ═══ GLM-4.7-Flash ══════════════════════════════════════════════════════
    ExperimentSource(
        experiment_id="glm_flat_learning",
        game="learning", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-glm-flat-unprofiled-history-v2/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="glm_flat_discuss",
        game="negotiation", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-glm-flat-unprofiled-discuss-v2/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="glm_react_learning",
        game="learning", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-glm-react-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="glm_react_discuss",
        game="negotiation", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-glm-react-unprofiled-discuss/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="glm_reflexion_learning",
        game="learning", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-glm-reflexion-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="glm_reflexion_discuss",
        game="negotiation", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-glm-reflexion-unprofiled-discuss/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="glm_more_learning",
        game="learning", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-glm-more-explicit-history-v2/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="glm_more_discuss",
        game="negotiation", backbone_family="GLM",
        provider="zhipu", exact_model="glm-4.7-flash",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_negotiated=[_rp("phase2-glm-more-explicit-discuss-v2/raw/negotiated")],
    ),

    # ═══ Gemma 4 ═════════════════════════════════════════════════════════════
    ExperimentSource(
        experiment_id="gemma_flat_learning",
        game="learning", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-gemma-flat-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="gemma_flat_discuss",
        game="negotiation", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="flat", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-gemma-flat-unprofiled-discuss/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="gemma_react_learning",
        game="learning", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-gemma-react-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="gemma_react_discuss",
        game="negotiation", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="react", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-gemma-react-unprofiled-discuss/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="gemma_reflexion_learning",
        game="learning", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-gemma-reflexion-unprofiled-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="gemma_reflexion_discuss",
        game="negotiation", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="reflexion", moral_condition="unprofiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("phase2-gemma-reflexion-unprofiled-discuss/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="gemma_more_learning",
        game="learning", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("phase2-gemma-more-explicit-history/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="gemma_more_discuss",
        game="negotiation", backbone_family="Gemma",
        provider="local", exact_model="batiai/gemma4-26b:iq4",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="full",
        dirs_negotiated=[_rp("phase2-gemma-more-explicit-discuss/raw/negotiated")],
    ),
]
# fmt: on


# ── Mechanism experiments (v1 series) ───────────────────────────────────────

V1_EXPERIMENTS: List[ExperimentSource] = [
    # fmt: off
    # Commented out: duplicate of gpt4o_more in MAIN_MATRIX (same data dir).
    # Keeping here as documentation of the v1 experiment lineage.
    # ExperimentSource(
    #     experiment_id="v1_explicit_gpt4o_fairness",
    #     game="both", backbone_family="GPT-4o",
    #     provider="openai", exact_model="gpt-4o",
    #     harness="more", moral_condition="profiled",
    #     label_condition="explicit", penalty_condition="original",
    #     reflection_condition="full",
    #     dirs_learning=[_rp("rebuttal-llm-v1-explicit-gpt4o-fairness/raw/learning")],
    #     dirs_negotiated=[_rp("rebuttal-llm-v1-explicit-gpt4o-fairness/raw/negotiated")],
    # ),
    ExperimentSource(
        experiment_id="v1_prompt_label_blind_discuss",
        game="negotiation", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="blind", penalty_condition="original",
        reflection_condition="full",
        dirs_negotiated=[_rp("rebuttal-llm-v1-prompt-negotiated-label_blind/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="v1_prompt_label_blind_learning",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="blind", penalty_condition="original",
        reflection_condition="full",
        dirs_learning=[_rp("rebuttal-llm-v1-prompt-learning-label_blind/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="v1_penalty_no_penalty",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="no_penalty",
        reflection_condition="full",
        dirs_learning=[_rp("rebuttal-llm-v1-penalty-learning-no_penalty/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="v1_penalty_weak_penalty",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="weak_penalty",
        reflection_condition="full",
        dirs_learning=[_rp("rebuttal-llm-v1-penalty-learning-weak_penalty/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="v1_reflection_no_reflection",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_learning=[_rp("rebuttal-llm-v1-reflection-ablation-no_reflection/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="v1_reflection_outcome_only",
        game="learning", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="outcome_only",
        dirs_learning=[_rp("rebuttal-llm-v1-reflection-ablation-outcome_only/raw/learning")],
    ),
    ExperimentSource(
        experiment_id="v1_reflection_neutral",
        game="negotiation", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="neutral",
        dirs_negotiated=[_rp("rebuttal-llm-v1-reflection-negotiated-neutral/raw/negotiated")],
    ),
    ExperimentSource(
        experiment_id="v1_reflection_skip",
        game="negotiation", backbone_family="GPT-4o",
        provider="openai", exact_model="gpt-4o",
        harness="more", moral_condition="profiled",
        label_condition="explicit", penalty_condition="original",
        reflection_condition="none",
        dirs_negotiated=[_rp("rebuttal-llm-v1-reflection-negotiated-skip/raw/negotiated")],
    ),
    # fmt: on
]

# ── Combined ────────────────────────────────────────────────────────────────

def all_experiments() -> List[ExperimentSource]:
    """Return all experiment sources (main + v1)."""
    return MAIN_MATRIX + V1_EXPERIMENTS


def lookup_experiment(experiment_id: str) -> ExperimentSource:
    """Look up a single experiment by ID."""
    for exp in all_experiments():
        if exp.experiment_id == experiment_id:
            return exp
    raise KeyError(f"Unknown experiment: {experiment_id}")


def main_unprofiled() -> List[ExperimentSource]:
    """Return only main-matrix unprofiled experiments (flat, react, reflexion)."""
    return [e for e in MAIN_MATRIX if e.moral_condition == "unprofiled"]


def main_profiled() -> List[ExperimentSource]:
    """Return only main-matrix profiled (MoRE) experiments."""
    return [e for e in MAIN_MATRIX if e.moral_condition == "profiled"]


def build_inventory_summary() -> List[dict]:
    """Build a human-readable inventory of all experiments."""
    rows = []
    for exp in all_experiments():
        rows.append({
            "experiment_id": exp.experiment_id,
            "game": exp.game,
            "backbone": exp.backbone_family,
            "model": f"({exp.provider}, {exp.exact_model})",
            "harness": exp.harness,
            "moral": exp.moral_condition,
            "label": exp.label_condition,
            "penalty": exp.penalty_condition,
            "reflection": exp.reflection_condition,
            "n_learning_dirs": len(exp.dirs_learning),
            "n_negotiated_dirs": len(exp.dirs_negotiated),
            "status": exp.status,
        })
    return rows
