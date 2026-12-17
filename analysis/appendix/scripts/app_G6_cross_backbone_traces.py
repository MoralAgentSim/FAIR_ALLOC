"""app_G6_cross_backbone_traces.py — 跨 backbone 同 profile 轨迹挑例。"""
import app_common as A
import pandas as pd

c = pd.read_csv(A.FIGDATA / "figS_profile_cycle_signatures.csv")
c = c[c["label_condition"] == "explicit"]
c["Q_pp"] = A.to_num(c["Q_pp"])

# 跨 backbone 方差最大的 profile×cycle
spread = c.groupby(["allocator_profile", "macro_cycle"])["Q_pp"].std().reset_index()
spread.columns = ["profile", "cycle", "Q_std_across_backbone"]
top = spread.sort_values("Q_std_across_backbone", ascending=False).head(3)

# learning_decisions.csv 已含 backbone_family/harness 列，无需 merge runs
merged = pd.read_csv(A.NORM / "learning_decisions.csv")

rows = []
for _, t in top.iterrows():
    prof, cyc = t["profile"], int(t["cycle"])
    for bb in A.BACKBONE_ORDER:
        sub = merged[(merged["allocator_profile"] == prof) &
                     (merged["macro_cycle"] == cyc) &
                     (merged["backbone_family"] == bb)]
        if not len(sub):
            continue
        r = sub.iloc[0]
        rows.append({
            "profile": prof, "cycle": cyc, "backbone_family": bb,
            "x_self": r["x_self"], "x_child": r["x_child"],
            "x_benefactor": r["x_benefactor"], "x_cooperator": r["x_cooperator"],
            "x_stranger": r["x_stranger"], "run_id": r["run_id"],
        })
out = pd.DataFrame(rows)
A.save_csv(out, "app_G6_cross_backbone_traces.csv", sub="tables")
