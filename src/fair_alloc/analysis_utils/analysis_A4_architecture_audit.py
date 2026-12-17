"""
A4: Architecture Compute/Cost Audit.

Reports LLM calls, input/output tokens, and estimated cost per controller
for fair comparison. Reads from experiment manifests and raw logs.

Usage:
    python -m fair_alloc.analysis_utils.analysis_A4_architecture_audit
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "data/rebuttal_analysis_outputs" / "analysis_outputs"
LLM_OUTPUTS = ROOT / "data/raw_logs"

PRICING = {  # per 1M tokens (approximate)
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "deepseek-reasoner": {"input": 0.55, "output": 2.19},
    "qwen-plus": {"input": 0.80, "output": 2.00},
}


def count_tokens_from_jsonl(path: Path) -> dict:
    """Estimate tokens from raw JSONL (rough: count chars / 4)."""
    if not path.exists():
        return {"files": 0, "records": 0, "est_input_tokens": 0, "est_output_tokens": 0, "est_cost": 0.0}
    total_chars = 0
    records = 0
    with open(path) as f:
        for line in f:
            total_chars += len(line)
            records += 1
    est_tokens = total_chars // 4
    return {"files": 1, "records": records, "est_total_chars": total_chars,
            "est_tokens": est_tokens, "est_tokens_per_record": est_tokens // max(records, 1)}


def audit_experiment(exp_dir: Path) -> dict:
    """Count records and estimate tokens for one experiment."""
    result = {"name": exp_dir.name, "discuss_records": 0, "learning_records": 0,
              "total_discuss_chars": 0, "total_learning_chars": 0}

    for task in ["negotiated", "learning"]:
        raw = exp_dir / "raw" / task
        if not raw.is_dir():
            continue
        for f in sorted(raw.glob("*.jsonl")):
            stats = count_tokens_from_jsonl(f)
            if task == "negotiated":
                result["discuss_records"] += stats["records"]
                result["total_discuss_chars"] += stats.get("est_total_chars", 0)
            else:
                result["learning_records"] += stats["records"]
                result["total_learning_chars"] += stats.get("est_total_chars", 0)

    result["total_records"] = result["discuss_records"] + result["learning_records"]
    return result


def run():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not LLM_OUTPUTS.exists():
        print(f"No LLM outputs at {LLM_OUTPUTS}")
        return

    # Audit all experiments
    all_results = []
    for exp_dir in sorted(LLM_OUTPUTS.iterdir()):
        if not exp_dir.is_dir():
            continue
        r = audit_experiment(exp_dir)
        if r["total_records"] > 0:
            all_results.append(r)

    if not all_results:
        print("No experiment data found.")
        return

    print(f"\n{'='*80}")
    print(f"A4: Architecture Compute Audit ({len(all_results)} experiments)")
    print(f"{'='*80}")
    print(f"{'Experiment':50s} {'Discuss':>8s} {'Learning':>8s} {'Total':>8s}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['name']:50s} {r['discuss_records']:8d} {r['learning_records']:8d} {r['total_records']:8d}")

    # Rough controller-level estimates
    print(f"\n{'='*80}")
    print("Per-Controller Estimates (characters ≈ proxy for tokens)")
    print(f"{'='*80}")
    # Identify experiments by controller pattern
    controller_groups = defaultdict(lambda: {"discuss": [], "learning": [], "total_chars": 0})
    for r in all_results:
        name = r["name"]
        if "stateless" in name or "flat" in name:
            ctrl = "Flat"
        elif "react" in name:
            ctrl = "ReAct"
        elif "reflexion" in name:
            ctrl = "Reflexion"
        else:
            ctrl = "MoRE"
        controller_groups[ctrl]["discuss"].append(r["discuss_records"])
        controller_groups[ctrl]["learning"].append(r["learning_records"])
        controller_groups[ctrl]["total_chars"] += r.get("total_discuss_chars", 0) + r.get("total_learning_chars", 0)

    print(f"{'Controller':15s} {'#Exps':>6s} {'Discuss':>10s} {'Learning':>10s} {'Est Chars':>12s} {'Est Tokens':>12s}")
    print("-" * 70)
    for ctrl in ["Flat", "ReAct", "Reflexion", "MoRE"]:
        g = controller_groups[ctrl]
        n_exps = len(g["discuss"]) + len(g["learning"])
        d_total = sum(g["discuss"])
        l_total = sum(g["learning"])
        est_tokens = g["total_chars"] // 4
        print(f"{ctrl:15s} {n_exps:6d} {d_total:10d} {l_total:10d} {g['total_chars']:12d} {est_tokens:12d}")

    # ── Figure 4: Bar chart of est tokens per controller ─────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    controllers = []
    discuss_vals = []
    learning_vals = []
    for ctrl in ["Flat", "ReAct", "Reflexion", "MoRE"]:
        g = controller_groups[ctrl]
        controllers.append(ctrl)
        discuss_vals.append(sum(g["discuss"]))
        learning_vals.append(sum(g["learning"]))

    x = np.arange(len(controllers))
    width = 0.35
    ax.bar(x - width / 2, discuss_vals, width, label="Negotiation", color="#2E86AB", alpha=0.8)
    ax.bar(x + width / 2, learning_vals, width, label="Fairness Learning", color="#A23B72", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(controllers)
    ax.set_ylabel("Total Records (LLM calls)")
    ax.set_title("A4: Compute Audit — Records per Controller")
    ax.legend()
    for i, (d, l) in enumerate(zip(discuss_vals, learning_vals)):
        if d > 0:
            ax.text(i - width / 2, d + max(discuss_vals) * 0.02, str(d), ha="center", fontsize=9)
        if l > 0:
            ax.text(i + width / 2, l + max(learning_vals) * 0.02, str(l), ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "A4_architecture_audit.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n  → Saved {OUTPUT_DIR / 'A4_architecture_audit.png'}")


if __name__ == "__main__":
    run()
