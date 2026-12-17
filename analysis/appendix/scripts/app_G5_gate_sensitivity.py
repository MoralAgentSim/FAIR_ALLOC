"""app_G5_gate_sensitivity.py — 初始 gate 阈值敏感性（按附录 tex 公式的 Q）。

在 conformant Q_norm（raw 尺度）上对 gate τ ∈ {0.0, 0.025, 0.05, 0.10} 重判 enacted
（等价于 Q_norm_pp > {0, 2.5, 5, 10}），统计每 τ 下 enacted 的 profile×backbone 计数。
"""
import pandas as pd
import app_common as A
import app_q_profile as QP

q = QP.compute_profile_q()

rows = []
for eps in [0.0, 0.025, 0.05, 0.10]:
    for bb in A.BACKBONE_ORDER:
        for prof in QP.PROFILE_ORDER:
            sub = q[(q["backbone_family"] == bb) & (q["allocator_profile"] == prof)]
            raw = float(sub["raw_init"].iloc[0]) if len(sub) else float("nan")
            rows.append({"gate": eps, "gate_pp": eps * 100, "backbone_family": bb,
                         "profile": prof,
                         "raw_init": round(raw, 4) if raw == raw else None,
                         "Q1_pp": round(float(sub["init_Q_norm_pp"].iloc[0]), 2) if len(sub) else None,
                         "enacted": bool(raw > eps) if raw == raw else False})
out = pd.DataFrame(rows)
A.save_csv(out, "app_G5_gate_sensitivity.csv", sub="tables")

summary = out.groupby(["gate", "gate_pp"])["enacted"].agg(["sum", "size"]).reset_index()
summary.columns = ["gate", "gate_pp", "n_enacted", "n_cells"]
print(summary.to_string(index=False))
