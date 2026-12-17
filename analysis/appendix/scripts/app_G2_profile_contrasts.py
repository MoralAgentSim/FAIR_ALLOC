"""app_G2_profile_contrasts.py — MoRE−Flat 的 balanced mean + 4-profile 分开。

figS_matched_contrasts.csv 的 contrast 值：ReAct−Flat / Reflexion−Flat / MoRE–Kin−Flat /
MoRE–Recip−Flat / MoRE–Univ−Flat / MoRE–Self−Flat（注意 profile 是缩写，且 minus 为 U+2212）。
"""
import app_common as A
import pandas as pd

d = pd.read_csv(A.FIGDATA / "figS_matched_contrasts.csv")  # 268 行
more = d[d["contrast"].str.startswith("MoRE–")].copy()
more["profile"] = more["contrast"].str.replace("−Flat", "", regex=False)  # 如 MoRE–Kin
more["profile"] = more["profile"].str.replace("MoRE–", "", regex=False)

# balanced mean = 4 profile 均值（按 backbone×game×metric）
bal = (more.groupby(["game", "backbone_family", "metric"])["estimate"]
          .agg(["mean", "min", "max", "count"]).reset_index()
          .rename(columns={"mean": "balanced_mean", "min": "profile_min",
                           "max": "profile_max", "count": "n_profiles"}))
A.save_csv(bal, "app_G2_profile_balanced.csv", sub="tables")
A.save_csv(more, "app_G2_profile_specific.csv", sub="tables")
