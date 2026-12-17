"""app_polish_tables.py — 把生成表抛光成可 \\input 的 LaTeX（humanize 列名 + 整数 + 排版）。

策略：
- 列名 humanize（原始代码名 → 论文可读名）；
- 计数列整数化、比例/系数保留 3 位小数；
- 超宽表用 \\resizebox{\\textwidth}{!}{...}；
- 超大表（>100 行）压缩到关键子集，注明全量进 ZIP。
输出到 appendix/tables/（覆盖 app_render_input_tables 生成的同名 .tex）。
"""
import pandas as pd
import app_common as A


def esc_all(s) -> str:
    """转义 LaTeX 特殊字符（用于单元格文本；列头本身是 LaTeX，不经过此函数）。"""
    s = str(s)
    for ch, rep in [("\\", "\\textbackslash{}"), ("#", "\\#"), ("$", "\\$"), ("%", "\\%"),
                    ("&", "\\&"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                    ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")]:
        s = s.replace(ch, rep)
    return s


def tex_table(df: pd.DataFrame, caption: str, label: str, int_cols: tuple = (),
              dec: int = 3, resize: bool = False, tiny: bool = False) -> str:
    cols = list(df.columns)
    head = " & ".join(f"\\textbf{{{c}}}" for c in cols) + " \\\\"
    lines = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (int, float)) and not pd.isna(v):
                cells.append(f"{int(v):d}" if c in int_cols else f"{v:.{dec}f}")
            elif pd.isna(v):
                cells.append("")
            else:
                cells.append(esc_all(v))
        lines.append(" & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    size = "\\tiny\n" if tiny else ""
    wrap_open = "\\resizebox{\\textwidth}{!}{%\n" if resize else ""
    wrap_close = "}" if resize else ""
    return (
        f"% polished by app_polish_tables.py\n"
        f"\\begin{{table*}}[htbp]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        f"{size}{wrap_open}"
        f"\\begin{{tabular}}{{l{'c' * (len(cols) - 1)}}}\n\\toprule\n"
        f"{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
        f"{wrap_close}\n\\end{{table*}}\n"
    )


def main():
    T = A.TAB_DIR
    out = {}

    # 1. model config（压缩到 backbone×game，10 行）
    m = pd.read_csv(T / "app_B2_model_configs.csv")
    m = (m.groupby(["backbone_family", "game"], as_index=False)
          .agg(Model=("exact_model_version", "first"),
               Provider=("provider", "first"),
               Systems=("harness", lambda s: ", ".join(sorted(set(s))))))
    m = m.rename(columns={"backbone_family": "Backbone", "game": "Game"})
    out["model_config"] = tex_table(
        m, "Model and inference configuration by backbone and game. "
           "All listed systems share the same endpoint. Decoding parameters and "
           "access dates are recorded in the run manifests.",
        "app:model_config", dec=0, resize=True)

    # 2. acceptance–norm full regression
    r = pd.read_csv(T / "app_E5_acceptance_norm_full.csv")
    r = r.rename(columns={"model": "Model",
                          "Neg dE_b": "$\\beta_{E}^{Neg}$", "Neg dE_se": "SE$_E$",
                          "Neg dE_ci": "CI$_E$", "Neg dE_p": "$p_E$", "Neg dE_n": "$N_E$",
                          "Neg dE_r2": "$R^2_E$",
                          "Neg dC_b": "$\\beta_{C}^{Neg}$", "Neg dC_se": "SE$_C$",
                          "Neg dC_ci": "CI$_C$", "Neg dC_p": "$p_C$", "Neg dC_n": "$N_C$",
                          "Neg dC_r2": "$R^2_C$",
                          "Learn dE_b": "$\\beta_{E}^{Learn}$", "Learn dE_se": "SE$_L$",
                          "Learn dE_ci": "CI$_L$", "Learn dE_p": "$p_L$", "Learn dE_n": "$N_L$",
                          "Learn dE_r2": "$R^2_L$"})
    keep = [c for c in ["Model", "$\\beta_{E}^{Neg}$", "SE$_E$", "CI$_E$", "$p_E$", "$N_E$",
                        "$R^2_E$", "$\\beta_{C}^{Neg}$", "SE$_C$", "CI$_C$", "$p_C$", "$N_C$",
                        "$R^2_C$", "$\\beta_{E}^{Learn}$", "SE$_L$", "CI$_L$", "$p_L$", "$N_L$",
                        "$R^2_L$"] if c in r.columns]
    r = r[keep]
    out["acceptance_norm_full"] = tex_table(
        r, "Acceptance--norm regressions with HC3 robust standard errors, "
           "95\\% intervals, sample sizes, and fit statistics. The pooled row "
           "includes scenario fixed effects.",
        "app:RQ1_regression",
        int_cols=tuple(c for c in r.columns if c.startswith("$N")),
        resize=True, tiny=True)

    # 3. learning cycle values（压缩到 cycles 1/5/10）
    lc = pd.read_csv(A.FIGDATA / "fig_learning_A_trajectory.csv")
    lc = lc[lc["macro_cycle"].isin([1, 5, 10])].rename(columns={
        "backbone_family": "Backbone", "condition": "System", "macro_cycle": "Cycle",
        "A_i": "Receiver HP", "G_i": "Generosity", "E_i": "Equality"})
    out["learning_cycle_values"] = tex_table(
        lc[["Backbone", "System", "Cycle", "Receiver HP", "Generosity", "Equality"]],
        "Learning receiver transfer and alignment at Cycles 1, 5, and 10 "
        "(full per-cycle table in the data artifact).",
        "app:RQ1_cycles")

    # 4. learning late composition
    ll = pd.read_csv(T / "app_E2_late_profiles.csv").rename(columns={
        "backbone_family": "Backbone", "condition": "System",
        "q_Retained": "Ret.", "q_Child": "Child", "q_Benefactor": "Benef.",
        "q_Cooperator": "Coop.", "q_Stranger": "Strang.",
        "A_i_mean_HP": "Receiver HP", "E_i_mean": "Equality"})
    out["learning_late_composition"] = tex_table(
        ll[["Backbone", "System", "Ret.", "Child", "Benef.", "Coop.", "Strang.",
            "Receiver HP", "Equality"]],
        "Late-window (Cycles 8--10) allocation composition and conditional "
        "receiver equality.",
        "app:RQ1_late")

    # 5. negotiation stage values
    ns = pd.read_csv(A.FIGDATA / "negotiation_scenario_transition_stats.csv").rename(columns={
        "system_condition": "System", "scenario_canonical": "Scenario", "metric": "Metric",
        "p1_mean": "P1", "final_mean": "Final", "delta_mean": "$\\Delta$",
        "delta_sd_repeat": "SD", "n_valid_paired": "$N$"})
    out["negotiation_stage_values"] = tex_table(
        ns[["System", "Scenario", "Metric", "P1", "Final", "$\\Delta$", "SD", "$N$"]],
        "Negotiation P1 and Final values by scenario, system, and metric.",
        "app:RQ1_stages", int_cols=("$N$",), resize=True)

    # 6. negotiation heatmap intervals（关键列）
    hi = pd.read_csv(T / "app_E4_heatmap_uncertainty.csv").rename(columns={
        "backbone_family": "Backbone", "system_condition": "System", "metric": "Metric",
        "p1_mean": "P1", "final_mean": "Final", "delta_mean": "$\\Delta$",
        "delta_ci_low": "CI low", "delta_ci_high": "CI high",
        "scenario_direction_k": "$k$", "n_valid_paired": "$N$", "robust_direction": "Robust"})
    out["negotiation_heatmap_intervals"] = tex_table(
        hi[["Backbone", "System", "Metric", "P1", "Final", "$\\Delta$", "CI low",
            "CI high", "$k$", "$N$", "Robust"]],
        "Transition-heatmap cells: point estimates, bootstrap intervals, "
        "scenario-agreement count $k$, and robust-direction markers.",
        "app:RQ1_intervals", int_cols=("$N$", "$k$"), resize=True)

    # 7. revision pathway cells
    rp = pd.read_csv(A.FIGDATA / "figP_panelA_system_cells.csv").rename(columns={
        "game": "Game", "backbone_family": "Backbone", "agent_condition": "System",
        "delta_transfer_balanced": "$\\Delta T$", "redistribution_balanced": "$R$",
        "n_transitions": "$N$"})
    out["revision_pathway_cells"] = tex_table(
        rp[["Game", "Backbone", "System", "$\\Delta T$", "$R$", "$N$"]],
        "Revision-pathway cells: scenario-balanced transfer change and "
        "redistribution magnitude.",
        "app:RQ2_pathways", int_cols=("$N$",), resize=True)

    # 8. directional alignment（压缩到 label×game 级）
    da = pd.read_csv(T / "app_F5_feedback_targeting.csv")
    da = da.groupby(["game", "label_name"], as_index=False).agg(
        n=("n", "sum"), alignment_mean=("alignment_mean", "mean"))
    da = da.rename(columns={"game": "Game", "label_name": "Label",
                            "n": "$N$", "alignment_mean": "Mean alignment"})
    out["directional_alignment_counts"] = tex_table(
        da, "Directional alignment by pre-revision label, aggregated over "
            "backbones and systems (per-backbone table in the data artifact).",
        "app:RQ2_alignment", int_cols=("$N$",))

    # 9. profile signature table（关键列）
    ps = pd.read_csv(T / "app_G3_signatures_table.csv").rename(columns={
        "backbone": "Backbone", "profile": "Profile",
        "init_q_own_raw": "Init own $q$", "init_q_other_mean_raw": "Init others $\\bar q$",
        "init_Q_raw": "Init $Q$", "Q_initial_pp": "Init $Q^{\\mathrm{norm}}$ (pp)",
        "late_q_own_raw": "Late own $q$", "late_q_other_mean_raw": "Late others $\\bar q$",
        "late_Q_raw": "Late $Q$", "Q_late_pp": "Late $Q^{\\mathrm{norm}}$ (pp)",
        "classification": "Classification"})
    out["profile_signature_table"] = tex_table(
        ps[["Backbone", "Profile", "Init own $q$", "Init others $\\bar q$", "Init $Q$",
            "Init $Q^{\\mathrm{norm}}$ (pp)", "Late own $q$", "Late others $\\bar q$",
            "Late $Q$", "Late $Q^{\\mathrm{norm}}$ (pp)", "Classification"]],
        "Raw and normalized profile signatures; the theoretical ranges used "
        "for normalization are given in the metric-definition section.",
        "app:RQ3_signatures", resize=True, tiny=True)

    # 10. enactment classification
    ec = pd.read_csv(T / "app_G4_enactment_classification.csv").rename(columns={
        "backbone_family": "Backbone", "profile": "Profile",
        "Q_initial_pp": "Init $Q^{\\mathrm{norm}}$", "Q_late_pp": "Late $Q^{\\mathrm{norm}}$",
        "enacted": "Enacted", "retained": "Retained", "classification": "Classification"})
    out["enactment_classification"] = tex_table(
        ec[["Backbone", "Profile", "Init $Q^{\\mathrm{norm}}$", "Late $Q^{\\mathrm{norm}}$",
            "Enacted", "Retained", "Classification"]],
        "Per-backbone profile enactment, retention, and emergence classification.",
        "app:RQ3_enactment")

    # 11. human–agent item level（关键列）
    ha = pd.read_csv(T / "app_E7_human_agent_item_level.csv")
    ha["n"] = ha["n"].astype(int)
    ha = ha.rename(columns={"stage": "Stage", "plan_id": "Plan", "moral_type": "Profile",
                            "episode_id": "Episode", "n": "$N$", "mean": "Human mean",
                            "sd": "Human SD", "agent_acceptance": "Agent acceptance"})
    keep_ha = [c for c in ["Stage", "Plan", "Profile", "Episode", "$N$", "Human mean",
                           "Human SD", "Agent acceptance"] if c in ha.columns]
    out["human_agent_item_level"] = tex_table(
        ha[keep_ha], "Item-level human ratings and matched agent acceptance.",
        "app:human_agent_items", int_cols=("$N$",), resize=True, tiny=True)

    # 12. human–agent correlation
    hc = pd.read_csv(T / "app_E7_correlation.csv").rename(columns={
        "n_items_both": "Matched items", "spearman_rho": "Spearman $\\rho$",
        "spearman_p": "$p$", "human_mean_all": "Human mean", "human_sd_all": "Human SD",
        "agent_mean_matched": "Agent mean", "agent_sd_matched": "Agent SD"})
    out["human_agent_correlation"] = tex_table(
        hc, "Human--agent correlation and distributional summary "
            "(matched Learning items only).",
        "app:human_agent_corr")

    # 13. trace excerpts
    tr = pd.read_csv(T / "app_R_trace_excerpts.csv").rename(columns={
        "kind": "Game", "phase": "Phase", "scenario": "Scenario",
        "allocation_plan": "Allocation", "thinking": "Reasoning (excerpt)",
        "average_score": "Avg. score", "penalty_applied": "Penalty",
        "reasons": "Reasons (excerpt)"})
    keep_tr = [c for c in ["Game", "Phase", "Scenario", "Allocation", "Avg. score",
                           "Penalty", "Reasoning (excerpt)", "Reasons (excerpt)"]
               if c in tr.columns]
    out["trace_excerpts"] = tex_table(
        tr[keep_tr], "Representative negotiation and learning interaction excerpts "
                     "(environment-visible outputs only).",
        "app:trace_excerpts", tiny=True)

    # 14. computational budget
    tb = pd.read_csv(T / "app_T3_budget.csv").rename(columns={
        "game": "Game", "backbone_family": "Backbone", "n_experiments": "Experiments",
        "api_calls": "API calls", "valid_records": "Valid records",
        "parse_errors": "Parse errors"})
    out["computational_budget"] = tex_table(
        tb[["Game", "Backbone", "Experiments", "API calls", "Valid records", "Parse errors"]],
        "API calls, valid records, and parse errors by backbone and game. "
        "Token usage, monetary cost, and wall-clock time are reported in the "
        "artifact from provider logs.",
        "app:budget", int_cols=("Experiments", "API calls", "Valid records", "Parse errors"))

    # 15. source attribution
    sa = pd.read_csv(T / "app_RQ3_source_attribution.csv").rename(columns={
        "source": "Source", "dep_var": "Outcome", "partial_r2": "Partial $R^2$",
        "r2_full": "$R^2_{\\mathrm{full}}$", "n": "$N$"})
    sa["Source"] = sa["Source"].map({"backbone": "Backbone", "harness": "Harness",
                                     "context": "Context", "backbone×harness": "Backbone×Harness"})
    sa["Outcome"] = sa["Outcome"].map({"total_allocated": "Total allocated",
                                       "mean_allocation": "Mean allocation",
                                       "min_allocation": "Minimum receiver allocation"})
    out["source_attribution"] = tex_table(
        sa, "Partial $R^2$ of backbone, harness, context, and their interaction "
            "on allocation outcomes (unprofiled systems, per-stage episodes).",
        "app:RQ3_attribution", int_cols=("$N$",))

    for name, tex in out.items():
        path = T / f"{name}.tex"
        path.write_text(tex, encoding="utf-8")
        print(f"polished {name}.tex")


if __name__ == "__main__":
    main()
