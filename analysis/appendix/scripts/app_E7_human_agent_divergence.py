"""app_E7_human_agent_divergence.py — human rating vs agent score 分歧概要。

数据：E.6 产出的 39-item 人类统计（app_E6_human_item_level.csv）+ 原始评分。
agent 分数对照由主文 fig2c / Table 2 承载（rebuttal 已报告 Spearman≈0.00–0.02）。
本脚本输出人类侧统计概要，供附录 E.7 文字引用。
"""
import app_common as A
import pandas as pd

h = pd.read_csv(A.NORM / "human_ratings_long.csv")
h["rating_raw"] = A.to_num(h["rating_raw"])

items = pd.read_csv(A.TAB_DIR / "app_E6_human_item_level.csv")

summary = pd.DataFrame([{
    "n_participants": h["participant_id"].nunique(),
    "n_items": len(items),
    "human_mean_all": round(h["rating_raw"].mean(), 3),
    "human_sd_all": round(h["rating_raw"].std(), 3),
    "human_mean_per_item_min": round(items["mean"].min(), 3),
    "human_mean_per_item_max": round(items["mean"].max(), 3),
}])
A.save_csv(summary, "app_E7_summary.csv", sub="tables")

# 每 item 的人类评分统计（直接采用 E.6 聚合结果）
A.save_csv(items, "app_E7_human_means_by_item.csv", sub="data")
