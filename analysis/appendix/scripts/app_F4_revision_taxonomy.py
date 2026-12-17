"""app_F4_revision_taxonomy.py — transition 分类计数表。

规则（阈值参考 figP_transitions.csv 的 redistribution_threshold 语义）：
- negligible：|ΔT| < 0.5 且 R < 0.5
- mostly_more_transfer：ΔT ≥ 0.5 且 R < 0.5
- mostly_less_transfer：ΔT ≤ -0.5 且 R < 0.5
- mostly_redistribution：|ΔT| < 0.5 且 R ≥ 0.5
- mixed：其余
"""
import app_common as A
import pandas as pd

d = pd.read_csv(A.FIGDATA / "figP_transitions.csv")  # 1577 行
d["delta_transfer"] = A.to_num(d["delta_transfer"])
d["redistribution_magnitude"] = A.to_num(d["redistribution_magnitude"])


def classify(r):
    dt, R = r["delta_transfer"], r["redistribution_magnitude"]
    if abs(dt) < 0.5 and R < 0.5:
        return "negligible_revision"
    if dt >= 0.5 and R < 0.5:
        return "mostly_more_transfer"
    if dt <= -0.5 and R < 0.5:
        return "mostly_less_transfer"
    if abs(dt) < 0.5 and R >= 0.5:
        return "mostly_redistribution"
    return "mixed_revision"


d["class"] = d.apply(classify, axis=1)
counts = d.groupby(["game", "class"]).size().rename("n").reset_index()
A.save_csv(counts, "app_F4_revision_taxonomy.csv", sub="tables")
print(d["class"].value_counts().to_dict())
