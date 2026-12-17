"""app_F6_failure_cases.py — 4 类 failure 各挑 Top-1。"""
import app_common as A
import pandas as pd

tr = pd.read_csv(A.FIGDATA / "figP_transitions.csv")
tr["delta_transfer"] = A.to_num(tr["delta_transfer"])
tr["redistribution_magnitude"] = A.to_num(tr["redistribution_magnitude"])

rows = []
# (1) stable total but recipient replacement：|ΔT| 最小但 R 最大（在 redistribution-eligible 且 transfer 近稳中取 R 最大）
s1 = (tr[(tr["zero_transfer_case"] == "both_positive") & (tr["delta_transfer"].abs() < 1.0)]
        .sort_values("redistribution_magnitude", ascending=False).head(1)
        .assign(case="stable_total_receiver_replacement"))
rows.append(s1)
# (2) zero transfer 且 receiver equality 未定义
s2 = tr[tr["zero_transfer_case"] == "both_zero"].head(1).assign(case="zero_transfer_undefined_equality")
rows.append(s2)
# (3) 大 transfer 增加但 redistribution 小
s3 = (tr[(tr["delta_transfer"] > 0) & (tr["redistribution_magnitude"] < 0.5)]
        .sort_values("delta_transfer", ascending=False).head(1)
        .assign(case="large_transfer_low_redistribution"))
rows.append(s3)
# (4) 低方差来自 withhold（selfish：learning 中 transfer 长期为 0）→ 用 zero_transfer 的 selfish 行
s4 = (tr[(tr["zero_transfer_case"] == "both_zero") & (tr["allocator_profile"].isin(
            ["reproductive_selfish", "MoRE–Selfish"]))]
        .head(1).assign(case="low_variance_from_withholding"))
if len(s4) == 0:
    s4 = tr[tr["zero_transfer_case"] == "both_zero"].head(1).assign(case="low_variance_from_withholding")
rows.append(s4)

out = pd.concat(rows, ignore_index=True)[["case", "game", "backbone_family", "harness",
                                          "allocator_profile", "delta_transfer",
                                          "redistribution_magnitude", "transition_id"]]
A.save_csv(out, "app_F6_failure_cases.csv", sub="tables")
