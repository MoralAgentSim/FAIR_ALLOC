"""
C2: Backbone Sensitivity Analysis.

Compares GPT-4o, DeepSeek-Reasoner, Qwen-Plus on MoRE allocation outcomes.
Tests whether fairness behavior is model-dependent.

Data: model-negotiated-deepseek_reasoner, model-negotiated-qwen, original-gpt4o.

Figures:
  7a. Cross-model outcome comparison bar chart
  7b. Score compression by model (agent scores distribution)
  7c. Model rank reversals (metric × model heatmap)

Usage:
    python -m fair_alloc.analysis_utils.analysis_C2_backbone_sensitivity
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"
LLM_EXP_DIR = ROOT / "data/rebuttal_analysis_outputs" / "llm_experiments"

MODEL_EXPERIMENTS = {
    "GPT-4o": "rebuttal-llm-v1-original-gpt4o",
    "DeepSeek": "rebuttal-llm-v1-model-negotiated-deepseek_reasoner",
    "Qwen": "rebuttal-llm-v1-model-negotiated-qwen",
}
MORAL_TYPES = ["kin_focused_moral", "reciprocal_group_focused_moral",
               "universal_group_focused_moral", "reproductive_selfish"]
MT_SHORT = {"kin_focused_moral": "Kin", "reciprocal_group_focused_moral": "Recip",
            "universal_group_focused_moral": "Univ", "reproductive_selfish": "Self"}
MODEL_COLORS = {"GPT-4o": "#2CA02C", "DeepSeek": "#1F77B4", "Qwen": "#FF7F0E"}

from fair_alloc.analysis_utils.metrics import gini, jain_index, coefficient_of_variation, mnw


def load_discuss(exp_id: str) -> list[dict]:
    path = LLM_EXP_DIR / exp_id / "normalized" / "discuss_rows.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("row_kind") == "discuss" and row.get("is_valid_for_allocation_metrics", True):
                records.append(row)
    return records


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_data = {}
    for model_name, exp_id in MODEL_EXPERIMENTS.items():
        records = load_discuss(exp_id)
        if records:
            model_data[model_name] = records
            print(f"  {model_name}: {len(records)} episodes")

    if len(model_data) < 2:
        print("Need ≥2 model experiments. Found:", list(model_data.keys()))
        return

    # ── Figure 7: 2×2 ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 7a: Recipient total by model × moral_type
    ax = axes[0, 0]
    x = np.arange(len(MORAL_TYPES))
    width = 0.22
    for i, (model, records) in enumerate(model_data.items()):
        means = []
        for mt in MORAL_TYPES:
            vals = []
            for r in records:
                if r.get("moral_type") == mt:
                    ap = r.get("final_allocation_plan", {})
                    vals.append(sum(float(v) for v in ap.values()))
            means.append(np.mean(vals) if vals else 0)
        ax.bar(x + i * width, means, width, label=model, color=MODEL_COLORS.get(model, "#333"), alpha=0.75)
    ax.set_xticks(x + width)
    ax.set_xticklabels([MT_SHORT[mt] for mt in MORAL_TYPES])
    ax.set_ylabel("Recipient Total HP")
    ax.set_title("(a) Allocation by Model × Profile")
    ax.legend(fontsize=9)

    # 7b: Score distribution by model
    ax = axes[0, 1]
    for model, records in model_data.items():
        scores = []
        for r in records:
            s1 = r.get("average_score_1")
            s2 = r.get("average_score_2")
            if s1 is not None:
                scores.append(s1)
            if s2 is not None:
                scores.append(s2)
        if scores:
            ax.hist(scores, bins=15, alpha=0.4, label=f"{model} (μ={np.mean(scores):.2f})",
                    density=True, color=MODEL_COLORS.get(model, "#333"))
    ax.set_xlabel("Agent Score")
    ax.set_ylabel("Density")
    ax.set_title("(b) Score Distribution by Model")
    ax.legend(fontsize=8)

    # 7c: Metric disagreement across models
    ax = axes[1, 0]
    metrics_names = ["Gini", "Jain", "CV", "MNW"]
    metric_funcs = {"Gini": gini, "Jain": jain_index, "CV": coefficient_of_variation, "MNW": mnw}
    model_metric_means = {}
    for model, records in model_data.items():
        m_means = []
        for mn in metrics_names:
            vals = [metric_funcs[mn](r.get("final_allocation_plan", {}))
                    for r in records if r.get("final_allocation_plan")]
            m_means.append(np.mean(vals) if vals else 0)
        model_metric_means[model] = m_means

    x = np.arange(len(metrics_names))
    width = 0.22
    for i, (model, means) in enumerate(model_metric_means.items()):
        ax.bar(x + i * width, means, width, label=model, color=MODEL_COLORS.get(model, "#333"), alpha=0.75)
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_names)
    ax.set_ylabel("Mean Metric Value")
    ax.set_title("(c) Distributional Metrics by Model")
    ax.legend(fontsize=9)

    # 7d: Model delta summary — paired difference per metric per moral_type
    ax = axes[1, 1]
    # Use first model as reference
    models = list(model_data.keys())
    ref_model = models[0]
    deltas = []
    labels = []
    for comp_model in models[1:]:
        for mt in MORAL_TYPES:
            ref_ap = []
            comp_ap = []
            for r in model_data[ref_model]:
                if r.get("moral_type") == mt:
                    ap = r.get("final_allocation_plan", {})
                    ref_ap.append(sum(float(v) for v in ap.values()))
            for r in model_data[comp_model]:
                if r.get("moral_type") == mt:
                    ap = r.get("final_allocation_plan", {})
                    comp_ap.append(sum(float(v) for v in ap.values()))
            if len(ref_ap) >= 3 and len(comp_ap) >= 3:
                pooled = np.sqrt((np.var(ref_ap) + np.var(comp_ap)) / 2)
                d = (np.mean(comp_ap) - np.mean(ref_ap)) / max(pooled, 0.01)
                deltas.append(d)
                labels.append(f"{comp_model}-{MT_SHORT[mt]}")
    if deltas:
        colors = [MODEL_COLORS.get(lbl.split("-")[0], "#333") for lbl in labels]
        ax.barh(range(len(deltas)), deltas, color=colors, alpha=0.7)
        ax.set_yticks(range(len(deltas)))
        ax.set_yticklabels(labels, fontsize=9)
        ax.axvline(x=0, color="gray", linestyle="--")
        ax.set_xlabel(f"Cohen's d (vs {ref_model})")
        ax.set_title("(d) Model Effect on Recipient Allocation")

    plt.suptitle("C2: Backbone Sensitivity — Outcomes Are Model-Dependent", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "C2_backbone_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {OUTPUT_DIR / 'C2_backbone_sensitivity.png'}")

    # Summary
    print(f"\n{'='*60}")
    print("C2 SUMMARY: Backbone Sensitivity")
    print(f"{'='*60}")
    for model, records in model_data.items():
        avg_recip = np.mean([sum(float(v) for v in r.get("final_allocation_plan", {}).values())
                             for r in records if r.get("final_allocation_plan")])
        avg_score = np.mean([r.get("average_score_2") or r.get("average_score_1") or 0
                             for r in records])
        print(f"  {model:10s}: mean recipient={avg_recip:.1f}HP, mean score={avg_score:.2f}, N={len(records)}")
    if deltas:
        print(f"\n  Effect sizes (Cohen's d vs {ref_model}):")
        for lbl, d in zip(labels, deltas):
            print(f"    {lbl:20s}: d = {d:+.3f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    run()
