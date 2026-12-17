"""app_render_input_tables.py — 把 RQ1/RQ2/RQ3 数据渲染成 tex \\input 用的 LaTeX 表。

覆盖 fair_alloc_appendix_body.tex 的 TODO#4/#5/#6：把已生成的 CSV 转成
appendix/tables/<name>.tex，供 tex 用 \\input{appendix/tables/<name>} 引用。
大表（Learning 全 cycle 轨迹）渲染关键 cycle（1/5/10）压缩版；其余全量。
"""
import pandas as pd
import app_common as A


def render(df: pd.DataFrame, name: str, caption: str, label: str, n_dec: int = 3):
    path = A.TAB_DIR / f"{name}.tex"
    A.df_to_tex(df, path, caption=caption, label=label, n_dec=n_dec)
    print(f"{name}.tex ({len(df)} rows)")


def main():
    # ── RQ1（TODO#4）────────────────────────────────────────────────────────
    # (i) Learning cycle values — 压缩到 cycle 1/5/10
    traj = pd.read_csv(A.FIGDATA / "fig_learning_A_trajectory.csv")
    traj = traj[traj["macro_cycle"].isin([1, 5, 10])].sort_values(
        ["backbone_family", "condition", "macro_cycle"])
    render(traj[["backbone_family", "condition", "macro_cycle", "A_i", "G_i", "E_i"]],
           "learning_cycle_values",
           "Learning receiver transfer and alignment by backbone, system, and cycle "
           "(Cycles 1, 5, 10). $A_i$ is receiver HP, $G_i$ generosity share, $E_i$ equality alignment.",
           "app:RQ1_cycles")

    # (ii) Learning late composition
    render(pd.read_csv(A.TAB_DIR / "app_E2_late_profiles.csv"),
           "learning_late_composition",
           "Late-window (Cycles 8--10) allocation composition and conditional receiver equality.",
           "app:RQ1_late")

    # (iii) Negotiation stage values — scenario-transition stats（全量 stage 表进 ZIP）
    render(pd.read_csv(A.FIGDATA / "negotiation_scenario_transition_stats.csv"),
           "negotiation_stage_values",
           "Negotiation P1 and Final values by scenario, system, and metric.",
           "app:RQ1_stages")

    # (iv) Heatmap intervals
    render(pd.read_csv(A.TAB_DIR / "app_E4_heatmap_uncertainty.csv"),
           "negotiation_heatmap_intervals",
           "Transition-heatmap cell estimates, bootstrap intervals, scenario agreement, and "
           "robust-direction markers.",
           "app:RQ1_intervals")

    # (v) Acceptance–norm full regression
    render(pd.read_csv(A.TAB_DIR / "app_E5_acceptance_norm_full.csv"),
           "acceptance_norm_full",
           "Acceptance--norm regressions with HC3 robust standard errors, 95\\% intervals, "
           "sample sizes, and fit statistics. The pooled row includes scenario fixed effects.",
           "app:RQ1_regression")

    # ── RQ2（TODO#5）────────────────────────────────────────────────────────
    render(pd.read_csv(A.FIGDATA / "figP_panelA_system_cells.csv"),
           "revision_pathway_cells",
           "Revision-pathway cells: scenario-balanced transfer change and redistribution "
           "magnitude by backbone and system.",
           "app:RQ2_pathways")
    render(pd.read_csv(A.TAB_DIR / "app_F5_feedback_targeting.csv"),
           "directional_alignment_counts",
           "Directional alignment by pre-revision label, backbone, and system.",
           "app:RQ2_alignment")

    # ── RQ3（TODO#6）────────────────────────────────────────────────────────
    render(pd.read_csv(A.TAB_DIR / "app_G3_signatures_table.csv"),
           "profile_signature_table",
           "Raw and normalized profile signatures with theoretical normalization ranges "
           "(initial and late windows).",
           "app:RQ3_signatures")
    render(pd.read_csv(A.TAB_DIR / "app_G4_enactment_classification.csv"),
           "enactment_classification",
           "Per-backbone profile enactment, retention, and emergence classification.",
           "app:RQ3_enactment")

    # ── 复现/归档（TODO#1/#9/#10）───────────────────────────────────────────
    render(pd.read_csv(A.TAB_DIR / "app_B2_model_configs.csv"),
           "model_config",
           "Model and inference configuration by backbone, game, and harness.",
           "app:model_config")
    render(pd.read_csv(A.TAB_DIR / "app_T3_budget.csv"),
           "computational_budget",
           "API calls, valid records, and parse errors by backbone and game.",
           "app:budget")
    render(pd.read_csv(A.TAB_DIR / "app_R_trace_excerpts.csv"),
           "trace_excerpts",
           "Representative negotiation and learning interaction excerpts "
           "(environment-visible outputs only).",
           "app:traces")
    render(pd.read_csv(A.TAB_DIR / "app_E7_human_agent_item_level.csv"),
           "human_agent_item_level",
           "Item-level human ratings and matched agent acceptance.",
           "app:human_agent_items")
    render(pd.read_csv(A.TAB_DIR / "app_E7_correlation.csv"),
           "human_agent_correlation",
           "Human--agent correlation and distributional summary.",
           "app:human_agent_corr")
    render(pd.read_csv(A.TAB_DIR / "app_Q3_prompt_inventory.csv"),
           "prompt_inventory",
           "Collected prompt files and their SHA-256 prefixes.",
           "app:prompt_inventory")


if __name__ == "__main__":
    main()
