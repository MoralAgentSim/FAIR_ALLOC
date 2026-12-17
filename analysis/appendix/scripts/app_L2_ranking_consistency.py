"""app_L2_ranking_consistency.py — 5 指标跨条件的排序一致性（Kendall's tau）。"""
import app_common as A
import pandas as pd
from scipy.stats import kendalltau

r6 = pd.read_csv(A.REBUTTAL / "table_R6_expanded_metric_reporting.csv").copy()
for m in ("gini", "jain", "cv", "afgi", "mnw"):
    r6[m] = A.to_num(r6[m])

r6["cond_label"] = r6["game"] + "|" + r6["condition"]

# 方向：gini/cv/afgi 越低越好，jain/mnw 越高越好 → 统一转"越好排序"
metrics = {"gini": "min", "jain": "max", "cv": "min", "afgi": "min", "mnw": "max"}
ranks = {}
for m, direction in metrics.items():
    order = r6.sort_values(m, ascending=(direction == "min"))["cond_label"].tolist()
    ranks[m] = {c: i for i, c in enumerate(order)}

tau_rows = []
for a in metrics:
    for b in metrics:
        if a >= b:
            continue
        common = [c for c in r6["cond_label"] if c in ranks[a] and c in ranks[b]]
        tau, _ = kendalltau([ranks[a][c] for c in common], [ranks[b][c] for c in common])
        tau_rows.append({"metric_a": a, "metric_b": b, "kendall_tau": round(tau, 3), "n_common": len(common)})
A.save_csv(pd.DataFrame(tau_rows), "app_L2_ranking_consistency.csv", sub="tables")
