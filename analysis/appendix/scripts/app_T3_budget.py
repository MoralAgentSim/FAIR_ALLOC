"""app_T3_budget.py — 计算预算表（附录 T.3 / tex TODO#10）。

从 01_data_audit_summary.csv 汇总每 (game × backbone) 的 API calls（=total_lines）、
valid records、parse errors。tokens/成本/耗时不在现有数据中，标 NA 并在附录注明。
"""
import app_common as A
import pandas as pd

audit = pd.read_csv(A.SUMMARY / "01_data_audit_summary.csv")
for c in ["total_lines", "valid_records", "parse_errors"]:
    if c not in audit.columns:
        audit[c] = 0
    audit[c] = A.to_num(audit[c]).fillna(0)

g = (audit.groupby(["game", "backbone_family"])
        .agg(n_experiments=("experiment_id", "size"),
             api_calls=("total_lines", "sum"),
             valid_records=("valid_records", "sum"),
             parse_errors=("parse_errors", "sum"))
        .reset_index()
        .sort_values(["game", "backbone_family"]))
g["tokens_estimated"] = "NA"
g["cost_estimated"] = "NA"
A.save_csv(g, "app_T3_budget.csv", sub="tables")
print(g.to_string(index=False))
