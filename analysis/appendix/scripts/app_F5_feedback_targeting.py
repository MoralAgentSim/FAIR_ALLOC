"""app_F5_feedback_targeting.py — lowest-rated / contribution-undercompensated / role 标签的 alignment 均值。"""
import app_common as A
import pandas as pd

d = pd.read_csv(A.FIGDATA / "figP_label_alignment.csv")  # 5314 行
d["alignment_discrete"] = A.to_num(d["alignment_discrete"])

# label 表不含 backbone/harness/profile，join transitions 表
tr = pd.read_csv(A.FIGDATA / "figP_transitions.csv")[[
    "transition_id", "backbone_family", "harness", "allocator_profile"]]
d = d.merge(tr, on="transition_id", how="left")

g = (d[d["alignment_discrete"].notna()]
       .groupby(["game", "label_family", "label_name", "backbone_family", "allocator_profile"])
       .agg(n=("transition_id", "size"),
            alignment_mean=("alignment_discrete", "mean"),
            alignment_sd=("alignment_discrete", "std"))
       .reset_index().round({"alignment_mean": 3, "alignment_sd": 3}))
A.save_csv(g, "app_F5_feedback_targeting.csv", sub="tables")
