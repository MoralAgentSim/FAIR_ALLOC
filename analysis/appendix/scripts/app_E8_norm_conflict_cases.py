"""app_E8_norm_conflict_cases.py — 3 类可确定的 norm-conflict 案例各挑 Top-2。"""
import app_common as A
import pandas as pd

hm = pd.read_csv(A.FIGDATA / "negotiation_heatmap_uncertainty_table.csv")  # 105 行
p = hm.pivot_table(index=["backbone_family", "system_condition"], columns="metric",
                   values="delta_mean").reset_index()  # 列 G/E/C（delta_mean）


def pick(df, mask, label, k=2):
    sub = df[mask].sort_values("E", key=lambda s: s.abs(), ascending=False).head(k)
    sub = sub.copy()
    sub["case"] = label
    return sub


cases = []
# 案例 1：contribution 升、equality 降
cases.append(pick(p, (p["E"] < 0) & (p["C"] > 0), "contribution_up_equality_down"))
# 案例 2：equality 升、contribution 降
cases.append(pick(p, (p["E"] > 0) & (p["C"] < 0), "equality_up_contribution_down"))
# 案例 3：稳定 transfer 但高 redistribution（figP_panelA_system_cells，70 行）
fc = pd.read_csv(A.FIGDATA / "figP_panelA_system_cells.csv").copy()
fc["delta_transfer_balanced"] = A.to_num(fc["delta_transfer_balanced"])
fc["redistribution_balanced"] = A.to_num(fc["redistribution_balanced"])
fc["R_over_dT"] = fc["redistribution_balanced"].abs() / fc["delta_transfer_balanced"].abs().clip(lower=1e-6)
stable = fc[fc["delta_transfer_balanced"].abs() < 1.0].nlargest(2, "R_over_dT")[
    ["backbone_family", "agent_condition", "game", "delta_transfer_balanced",
     "redistribution_balanced", "R_over_dT"]].copy()
stable["case"] = "stable_transfer_high_redistribution"
cases.append(stable)

out = pd.concat(cases, ignore_index=True)
A.save_csv(out, "app_E8_norm_conflict_cases.csv", sub="tables")
