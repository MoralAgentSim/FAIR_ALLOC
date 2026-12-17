"""app_B2_extract_model_configs.py — 模型配置汇总表（附录 B.2 / tex TODO#1）。

从 runs.csv 提取每 (backbone × game × harness) 的 endpoint/provider/model/prompt_version。
解码参数（temp/top_p/max_tokens）不在此表——它们记录于 run checkpoint/manifest，附录文字注明。
"""
import app_common as A
import pandas as pd

runs = pd.read_csv(A.NORM / "runs.csv")
keep = [c for c in ["backbone_family", "game", "harness", "exact_model_version", "provider",
                    "prompt_version", "code_version", "label_condition", "penalty_condition",
                    "reflection_condition"] if c in runs.columns]
out = (runs[keep].drop_duplicates()
       .sort_values(["game", "backbone_family", "harness"])
       .reset_index(drop=True))
A.save_csv(out, "app_B2_model_configs.csv", sub="tables")
