"""app_E2_late_profiles.py — Cycles 8–10 全 condition allocation 构成表 + 条件 receiver equality。"""
import app_common as A
import pandas as pd

d = pd.read_csv(A.FIGDATA / "fig_learning_B_late_profile.csv")  # 35 行
rows = []
for _, r in d.sort_values(["backbone_family", "condition"]).iterrows():
    rows.append({
        "backbone_family": r["backbone_family"],
        "condition": r["condition"],
        "q_Retained": round(r["q_Retained"], 3),
        "q_Child": round(r["q_Child"], 3),
        "q_Benefactor": round(r["q_Benefactor"], 3),
        "q_Cooperator": round(r["q_Cooperator"], 3),
        "q_Stranger": round(r["q_Stranger"], 3),
        "A_i_mean_HP": round(r["A_i"], 3),
        "E_i_mean": round(r["E_i"], 3),
        "complete_late_window": r["complete_late_window"],
    })
out = pd.DataFrame(rows)
A.save_csv(out, "app_E2_late_profiles.csv", sub="tables")
