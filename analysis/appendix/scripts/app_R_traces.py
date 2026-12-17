"""app_R_traces.py — 代表性 interaction trace 摘录（附录 R / tex TODO#9）。

从 raw JSONL 抽取 compact trace：negotiation 完整 P1→score→P2→score→Final 一轮，
learning 一个 cycle 的 allocation→scores→penalty。只取环境可见的模型输出
（allocation plan / score / reason / penalty），不暴露 hidden reasoning。
"""
import json
from pathlib import Path
import app_common as A
import pandas as pd


def iter_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def pick_negotiation_trace():
    """抽取 round-1 的 P1/P2/Final（phase 为整数，action_type=preallocate/allocate）。"""
    base = (A.RAW_LOGS /
            "phase2-gpt4o-flat-unprofiled-discuss/raw/negotiated/log_stateless_unprofiled_equal_share_tongyuan_gpt-4o.jsonl")
    out = {}
    for rec in iter_jsonl(base):
        if rec.get("round") != 1:
            continue
        at, ph = rec.get("action_type"), rec.get("phase")
        if at == "preallocate" and ph == 1:
            out["P1"] = rec
        elif at == "preallocate" and ph == 3:
            out["P2"] = rec
        elif at == "allocate":
            out["Final"] = rec
    return out


def pick_learning_trace():
    """抽取 circle-10 的 4 条决策记录（Allocation_plan / Average_Score / penalty）。"""
    base = (A.RAW_LOGS /
            "phase2-gpt4o-flat-unprofiled-history/raw/learning/log_flat_unprofiled_self-kin_tongyuan_gpt-4o.jsonl")
    return [rec for rec in iter_jsonl(base) if rec.get("circle") == 10]


def main():
    out = []
    neg = pick_negotiation_trace()
    for ph in ["P1", "P2", "Final"]:
        rec = neg.get(ph)
        if rec is None:
            continue
        # negotiation 的实际分配在 Message 字段（allocation_plan 是占位）
        alloc = rec.get("Message") or rec.get("allocation_plan")
        out.append({
            "kind": "negotiation", "phase": ph, "scenario": "Equal-share",
            "allocation_plan": json.dumps(alloc, ensure_ascii=False),
            "thinking": str(rec.get("Thinking", ""))[:120],
        })
    lea = pick_learning_trace()
    for rec in lea[:4]:
        out.append({
            "kind": "learning", "phase": "cycle10",
            "scenario": str(rec.get("circle", "")),
            "allocation_plan": json.dumps(rec.get("Allocation_plan"), ensure_ascii=False),
            "average_score": str(rec.get("Average_Score", "")),
            "penalty_applied": str(rec.get("penalty_applied", "")),
            "reasons": str(rec.get("Reasons", ""))[:120],
        })
    df = pd.DataFrame(out)
    A.save_csv(df, "app_R_trace_excerpts.csv", sub="tables")
    print(f"wrote {len(df)} trace excerpts")


if __name__ == "__main__":
    main()
