"""app_convert_rebuttal.py — rebuttal R/Z 表 → appendix 表。"""
import app_common as A
import pandas as pd

REB = A.REBUTTAL
OUT = A.TAB_DIR


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(REB / name)


def drop_status(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in df.columns if c == "status"])


# --- H.2 Negotiation label-blind（R1 中 game==Negotiated）---
r1 = load("table_R1_prompt_sensitivity.csv")
h2 = drop_status(r1[r1["game"] == "Negotiated"]).reset_index(drop=True)
A.save_csv(h2, "app_H2_prompt_negotiated.csv", sub="tables")

# --- H.3 Learning label-blind（Z1b，8 行）---
z1b = load("table_Z1b_learning_prompt_sensitivity.csv")
A.save_csv(drop_status(z1b), "app_H3_prompt_learning.csv", sub="tables")

# --- I.1/I.2 Reflection/memory（R8 按 game 拆）---
r8 = load("table_R8_reflection_ablation.csv")
r8_neg = drop_status(r8[r8["game"] == "Negotiated"]).reset_index(drop=True)
r8_lea = drop_status(r8[r8["game"] == "Learning"]).reset_index(drop=True)
A.save_csv(r8_neg, "app_I1_reflection_negotiated.csv", sub="tables")
A.save_csv(r8_lea, "app_I2_reflection_learning.csv", sub="tables")

# --- J.2 Penalty profile（Z4a 全 prior + Z4b selfish 明细 + R3 聚合）---
z4a = load("table_Z4a_penalty_per_prior.csv")
z4b = load("table_Z4b_self_kin_diagnostic.csv")
r3 = load("table_R3_penalty_sensitivity.csv")
A.save_csv(drop_status(z4a), "app_J2_penalty_profiles.csv", sub="tables")
A.save_csv(drop_status(z4b), "app_J2_penalty_selfkin.csv", sub="tables")
A.save_csv(drop_status(r3), "app_J2_penalty_aggregate.csv", sub="tables")

# --- K.1–K.3 Cluster reanalysis（R2，4 行）---
r2 = load("table_R2_statistical_reanalysis.csv")
A.save_csv(drop_status(r2), "app_K_cluster_reanalysis.csv", sub="tables")

# --- L.1 / C.10 备选指标（R6，4 行）—— 已由 Task 1.6 归档，这里再写入一份带行列整理的版本 ---
r6 = load("table_R6_expanded_metric_reporting.csv")
A.save_csv(drop_status(r6), "app_L1_metric_sensitivity.csv", sub="tables")

# --- M.3 Rationale coding（R4，12 行）---
r4 = load("table_R4_structured_rationale_coding.csv")
A.save_csv(r4, "app_M3_rationale_coding.csv", sub="tables")

# --- N.4 Human protocol（R7，2 行）---
r7 = load("table_R7_human_validation_protocol.csv")
A.save_csv(drop_status(r7), "app_N4_human_protocol.csv", sub="tables")

# --- 汇总 LaTeX：把 H2/H3/I1/I2/J2/K/M3 转成一张 combined booktabs 附录表 ---
h2 = pd.read_csv(OUT / "app_H2_prompt_negotiated.csv")
A.df_to_tex(h2, OUT / "app_H2_prompt_negotiated.tex",
            caption="Prompt-realization sensitivity (Negotiation, explicit vs label-blind)",
            label="app:H2")
print("convert_rebuttal done")
