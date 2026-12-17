"""app_passthrough_tables.py — 把已生成的 CSV/tex 原样归档进 appendix tables/。"""
import app_common as A
import pandas as pd

# E.4 heatmap uncertainty（105 行）
A.save_csv(pd.read_csv(A.FIGDATA / "negotiation_heatmap_uncertainty_table.csv"),
           "app_E4_heatmap_uncertainty.csv", sub="tables")
# F.3 directional alignment 汇总（panelB system cells，245 行）
A.save_csv(pd.read_csv(A.FIGDATA / "figP_panelB_system_cells.csv"),
           "app_F3_alignment_cells.csv", sub="tables")
# L.1 / C.10 备选指标表（R6 4 行）
A.save_csv(pd.read_csv(A.REBUTTAL / "table_R6_expanded_metric_reporting.csv"),
           "app_C10_metric_sensitivity.csv", sub="tables")

# E.5 acceptance–norm 回归 LaTeX（主文 Table 1 展开版已存在于 06_tables，直接复制）
import shutil
shutil.copy(A.TABLES6 / "table_acceptance_norm_regression.tex",
            A.TAB_DIR / "app_E5_acceptance_norm_regression.tex")
print("E.5 regression tex copied")
