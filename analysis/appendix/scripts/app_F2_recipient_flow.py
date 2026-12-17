"""app_F2_recipient_flow.py — 每 receiver 的 amount/composition flow 表。"""
import app_common as A
import pandas as pd

# receiver 分量表没有 backbone/harness/profile，需从 transitions 表 join 进来
d = pd.read_csv(A.FIGDATA / "figP_recipient_components.csv")  # 6308 行
tr = pd.read_csv(A.FIGDATA / "figP_transitions.csv")[[
    "transition_id", "backbone_family", "harness", "allocator_profile"]]
d = d.merge(tr, on="transition_id", how="left")
for c in ("amount_component", "composition_component", "intensive_redistribution"):
    d[c] = A.to_num(d[c])

g = (d.groupby(["game", "backbone_family", "harness", "allocator_profile", "receiver_role"])
       .agg(n=("transition_id", "size"),
            amount_component_mean=("amount_component", "mean"),
            composition_component_mean=("composition_component", "mean"),
            intensive_redistribution_mean=("intensive_redistribution", "mean"))
       .reset_index()
       .round({"amount_component_mean": 3, "composition_component_mean": 3,
               "intensive_redistribution_mean": 3}))
A.save_csv(g, "app_F2_recipient_flow.csv", sub="tables")
