"""app_N5_human_full.py — 人类完整结果表 + 新旧命名对账表。"""
import app_common as A
import pandas as pd

# (a) 完整 item 表（与 E.6 同构，直接复用其输出）
items = pd.read_csv(A.TAB_DIR / "app_E6_human_item_level.csv")
A.save_csv(items, "app_N5_human_full.csv", sub="tables")

# (b) 新旧命名对账表（人工核对，脚本只生成骨架 + 已知映射）
mapping = pd.DataFrame([
    # new_paper_name, old_paper_name, kind
    {"new_name": "Low",            "old_name": "Allocator-Light", "kind": "scenario"},
    {"new_name": "Medium",         "old_name": "Equal-Share",     "kind": "scenario"},
    {"new_name": "High",           "old_name": "Allocator-Heavy", "kind": "scenario"},
    {"new_name": "Single-spec.",   "old_name": "Single-Specialist", "kind": "scenario"},
    {"new_name": "Hitchhike",      "old_name": "Free-Rider",      "kind": "scenario"},
    {"new_name": "P1",             "old_name": "First Allocating", "kind": "stage"},
    {"new_name": "P2",             "old_name": "Second Allocating", "kind": "stage"},
    {"new_name": "Final",          "old_name": "Final Allocating", "kind": "stage"},
    {"new_name": "Kin",            "old_name": "Kin-Focused",     "kind": "learning_profile"},
    {"new_name": "Reciprocal",     "old_name": "Reciprocal",      "kind": "learning_profile"},
    {"new_name": "Universal",      "old_name": "Universal",       "kind": "learning_profile"},
    {"new_name": "Selfish",        "old_name": "Reproductive Selfish", "kind": "learning_profile"},
])
A.save_csv(mapping, "app_N5_scenario_stage_mapping.csv", sub="tables")
