"""app_E6_human_item_level.py — human_ratings_long.csv → item-level 聚合表。

注意分组键：learning 的 plan_id 是 allocation 编码（不同 profile / Original-Ablation
可能共享同一 allocation → 同一 plan_id），必须按 (section, moral_type, episode_id)
分键才是 24 个问卷 item；negotiation 的 plan_id 唯一（5 场景 × 3 stage = 15 item），
按 plan_id 分键即可。合计 39 item。
"""
import app_common as A
import pandas as pd

d = pd.read_csv(A.NORM / "human_ratings_long.csv")
d["rating_raw"] = A.to_num(d["rating_raw"])


def summarize(df: pd.DataFrame, keys, aux) -> pd.DataFrame:
    g = (df.groupby(keys, dropna=False)
           .agg(n=("rating_raw", "size"),
                mean=("rating_raw", "mean"),
                sd=("rating_raw", "std"),
                **{c: (c, "first") for c in aux})
           .reset_index())
    g["se"] = g["sd"] / g["n"].pow(0.5)
    g["ci_lo"] = g["mean"] - 1.96 * g["se"]
    g["ci_hi"] = g["mean"] + 1.96 * g["se"]
    return g.round({"mean": 3, "sd": 3, "se": 3, "ci_lo": 3, "ci_hi": 3})


learn = d[d["stage"] == "learning"]
learn_g = summarize(
    learn, ["experiment_section", "moral_type", "episode_id"],
    aux=["plan_id", "allocation_pattern", "experiment_run_id"])
learn_g.insert(0, "stage", "learning")

neg = d[d["stage"] == "negotiation"]
neg_g = summarize(
    neg, ["plan_id", "allocation_pattern", "experiment_episode_id"],
    aux=["experiment_run_id"])
neg_g.insert(0, "stage", "negotiation")
neg_g["experiment_section"] = ""
neg_g["moral_type"] = ""
neg_g["episode_id"] = neg_g["experiment_episode_id"]

out = pd.concat([learn_g, neg_g], ignore_index=True)
A.save_csv(out, "app_E6_human_item_level.csv", sub="tables")
