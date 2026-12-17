"""app_q_profile.py — 按附录 tex 公式的 profile-signature Q（= figS_v2 语义）。

背景：`figS_profile_windows.csv`（figS_compute 输出）用的是 `Q_pp = 100×Q`，没有做
设计文档/tex 规定的"除以 q_m 理论范围"归一化，且 initial gate 用的是 3.33% 而非 5%。
本模块实现 tex 公式（与论文 Fig 6B 所用 figS_v2.py 一致）：

  q_norm    = (q_m − Q_MIN[m]) / (Q_MAX[m] − Q_MIN[m])     # 理论范围归一化到 [0,1]
  Q_norm    = q_norm(own) − mean(other q_norm)              # 同一归一化尺度的对比
  Q_norm_pp = Q_norm × 100
  initial   = Cycle 1；late = Cycles 8–10 均值
  enacted   = raw_init > 0.05；retained = (raw_init>0.05) and (raw_late>0.05)

输入：`results/fairness_audit/04_figure_data/figS_profile_cycle_signatures.csv`（含 q_* 列）。
输出：每 (backbone, profile) 一行，含设计文档 G.3 要求的 raw statistic / mean of other /
raw contrast / normalization range / normalized Q，以及 G.4 的 enactment 分类。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
FIGDATA = REPO_ROOT / "results/fairness_audit/04_figure_data"

PROFILE_ORDER = ["kin_focused_moral", "reciprocal_group_focused_moral",
                 "universal_group_focused_moral", "reproductive_selfish"]
PROFILE_TO_Q = {"kin_focused_moral": "q_kin", "reciprocal_group_focused_moral": "q_reciprocal",
                "universal_group_focused_moral": "q_universal", "reproductive_selfish": "q_selfish"}
Q_COLS = ["q_selfish", "q_kin", "q_reciprocal", "q_universal"]

# 理论范围（tex：divides Q_m by the theoretical range of q_m）——与 figS_v2.py 常量一致
Q_MIN = {"kin_focused_moral": -1 / 3, "reciprocal_group_focused_moral": -0.5,
         "universal_group_focused_moral": 0.0, "reproductive_selfish": 0.0}
Q_MAX = {"kin_focused_moral": 1.0, "reciprocal_group_focused_moral": 0.5,
         "universal_group_focused_moral": 0.2, "reproductive_selfish": 1.0}
EPS_Q = 0.05  # 论文/tex 的 "Q > 5%"（raw Q_norm 尺度）
LATE_CYCLES = [8, 9, 10]
MAIN_MORE_RUNS = ["gpt4o_more", "deepseek_more_learning", "glm_more_learning",
                  "gemma_more_learning", "qwen_more_learning"]


def compute_profile_q(csv_path: Path | None = None) -> pd.DataFrame:
    """按 tex 公式计算每 (backbone, profile) 的 Q 与 enactment 分类。"""
    csv_path = csv_path or (FIGDATA / "figS_profile_cycle_signatures.csv")
    pc = pd.read_csv(csv_path)
    qdf = pc[pc["allocator_profile"] != "unprofiled"].copy()
    qdf = qdf[qdf["run_id"].isin(MAIN_MORE_RUNS)].copy()

    # 理论范围归一化到 [0,1]
    qdf["q_norm"] = np.nan
    for p in PROFILE_ORDER:
        mask = qdf["allocator_profile"] == p
        qdf.loc[mask, "q_norm"] = (qdf.loc[mask, PROFILE_TO_Q[p]] - Q_MIN[p]) / (Q_MAX[p] - Q_MIN[p])

    # Q_norm = q_norm(own) − mean(other q_norm)，按 (run_id, macro_cycle) 分组（需 4 profile 齐全）
    qdf["Q_norm"] = np.nan
    qdf["q_own_raw"] = np.nan      # raw target statistic（cycle 内的 own q）
    qdf["q_other_mean_raw"] = np.nan  # mean of other profiles（同一 q 函数）
    for (run_id, cycle), grp in qdf.groupby(["run_id", "macro_cycle"], dropna=False):
        s = grp.dropna(subset=["q_norm"])
        if len(s) < 4:
            continue
        norm_lu = dict(zip(s["allocator_profile"], s["q_norm"]))
        raw_lu = {r["allocator_profile"]: r[PROFILE_TO_Q[r["allocator_profile"]]]
                  for _, r in s.iterrows()}
        for prof, own_norm in norm_lu.items():
            others = [p for p in norm_lu if p != prof]
            mask = (qdf["run_id"] == run_id) & (qdf["macro_cycle"] == cycle) & \
                   (qdf["allocator_profile"] == prof)
            qdf.loc[mask, "Q_norm"] = own_norm - np.mean([norm_lu[p] for p in others])
            qdf.loc[mask, "q_own_raw"] = raw_lu[prof]
            qdf.loc[mask, "q_other_mean_raw"] = np.mean([raw_lu[p] for p in others])
    qdf["Q_norm_pp"] = qdf["Q_norm"] * 100.0

    # 按 (backbone, profile) 聚合 initial (cycle 1) / late (cycles 8–10)
    rows = []
    for (bb, prof), g in qdf.groupby(["backbone_family", "allocator_profile"], dropna=False):
        c1 = g[g["macro_cycle"] == 1]
        lt = g[g["macro_cycle"].isin(LATE_CYCLES)]
        rows.append({
            "backbone_family": bb,
            "allocator_profile": prof,
            "q_min": Q_MIN[prof],
            "q_max": Q_MAX[prof],
            "init_q_own_raw": float(c1["q_own_raw"].mean()) if len(c1) else np.nan,
            "init_q_other_mean_raw": float(c1["q_other_mean_raw"].mean()) if len(c1) else np.nan,
            "init_Q_raw": float((c1["q_own_raw"] - c1["q_other_mean_raw"]).mean()) if len(c1) else np.nan,
            "init_Q_norm_pp": float(c1["Q_norm_pp"].mean()) if len(c1) else np.nan,
            "late_q_own_raw": float(lt["q_own_raw"].mean()) if len(lt) else np.nan,
            "late_q_other_mean_raw": float(lt["q_other_mean_raw"].mean()) if len(lt) else np.nan,
            "late_Q_raw": float((lt["q_own_raw"] - lt["q_other_mean_raw"]).mean()) if len(lt) else np.nan,
            "late_Q_norm_pp": float(lt["Q_norm_pp"].mean()) if len(lt) else np.nan,
            "raw_init": float(c1["Q_norm"].mean()) if len(c1) else np.nan,
            "raw_late": float(lt["Q_norm"].mean()) if len(lt) else np.nan,
            "n_init": len(c1), "n_late": len(lt),
        })
    out = pd.DataFrame(rows)
    out["enacted"] = out["raw_init"].fillna(0) > EPS_Q
    out["retained"] = (out["raw_init"].fillna(0) > EPS_Q) & (out["raw_late"].fillna(0) > EPS_Q)
    out["classification"] = out.apply(_classify, axis=1)
    return out


def compute_profile_q_cycles(csv_path: Path | None = None) -> pd.DataFrame:
    """逐 (backbone, profile, macro_cycle) 的 Q_norm_pp（用于 S7 跨 backbone 轨迹图）。"""
    csv_path = csv_path or (FIGDATA / "figS_profile_cycle_signatures.csv")
    pc = pd.read_csv(csv_path)
    qdf = pc[pc["allocator_profile"] != "unprofiled"].copy()
    qdf = qdf[qdf["run_id"].isin(MAIN_MORE_RUNS)].copy()
    qdf["q_norm"] = np.nan
    for p in PROFILE_ORDER:
        m = qdf["allocator_profile"] == p
        qdf.loc[m, "q_norm"] = (qdf.loc[m, PROFILE_TO_Q[p]] - Q_MIN[p]) / (Q_MAX[p] - Q_MIN[p])
    qdf["Q_norm"] = np.nan
    for (run_id, cycle), grp in qdf.groupby(["run_id", "macro_cycle"], dropna=False):
        s = grp.dropna(subset=["q_norm"])
        if len(s) < 4:
            continue
        lu = dict(zip(s["allocator_profile"], s["q_norm"]))
        for prof, own in lu.items():
            others = [p for p in lu if p != prof]
            mask = (qdf["run_id"] == run_id) & (qdf["macro_cycle"] == cycle) & \
                   (qdf["allocator_profile"] == prof)
            qdf.loc[mask, "Q_norm"] = own - np.mean([lu[p] for p in others])
    qdf["Q_norm_pp"] = qdf["Q_norm"] * 100.0
    out = (qdf.groupby(["backbone_family", "allocator_profile", "macro_cycle"])
             .agg(Q_norm_pp=("Q_norm_pp", "mean")).reset_index())
    return out


def _classify(r) -> str:
    """G.4 分类：not enacted / enacted and retained / enacted then lost / late emergence / unstable。"""
    init = r["raw_init"] if r["raw_init"] == r["raw_init"] else np.nan
    late = r["raw_late"] if r["raw_late"] == r["raw_late"] else np.nan
    if np.isnan(init) or np.isnan(late):
        return "unstable"
    enacted = init > EPS_Q
    retained = late > EPS_Q
    if enacted and retained:
        return "enacted_and_retained"
    if enacted and not retained:
        return "enacted_then_lost"
    if not enacted and retained:
        return "late_emergence"
    return "not_enacted"


if __name__ == "__main__":
    df = compute_profile_q()
    pd.set_option("display.width", 220)
    print(df[["backbone_family", "allocator_profile", "init_Q_norm_pp", "late_Q_norm_pp",
              "enacted", "retained", "classification"]].to_string(index=False))
