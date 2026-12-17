"""app_check_data.py — 核查 appendix 全部上游数据是否就位、行数是否达标。"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
FIGDATA = REPO / "results/fairness_audit/04_figure_data"
REB = REPO / "data" / "rebuttal_tables"

CHECKS = {
    "figS_matched_contrasts.csv": (268, None),
    "figP_transitions.csv": (1577, None),
    "figP_recipient_components.csv": (6308, None),
    "figP_label_alignment.csv": (5314, None),
    "figS_profile_windows.csv": (20, None),
    "figS_profile_cycle_signatures.csv": (200, None),
    "figS_control_signatures.csv": (232, None),
    "negotiation_heatmap_uncertainty_table.csv": (105, None),
    "negotiation_scenario_transition_stats.csv": (105, None),
    "negotiation_episode_transitions.csv": (2805, None),
    "negotiation_stage_metrics.csv": (2805, None),
    "fig_learning_A_trajectory.csv": (350, None),
    "fig_learning_B_late_profile.csv": (35, None),
    "table1_headline_estimands.csv": (11, None),
    "table2_moral_controllability.csv": (20, None),
    "table_R1_prompt_sensitivity.csv": (10, REB),
    "table_R2_statistical_reanalysis.csv": (4, REB),
    "table_R3_penalty_sensitivity.csv": (3, REB),
    "table_R4_structured_rationale_coding.csv": (12, REB),
    "table_R6_expanded_metric_reporting.csv": (4, REB),
    "table_R7_human_validation_protocol.csv": (2, REB),
    "table_R8_reflection_ablation.csv": (7, REB),
    "table_Z1b_learning_prompt_sensitivity.csv": (8, REB),
    "table_Z4a_penalty_per_prior.csv": (12, REB),
    "table_Z4b_self_kin_diagnostic.csv": (3, REB),
}

bad = 0
for name, (min_rows, base) in CHECKS.items():
    base = base or FIGDATA
    p = base / name
    if not p.exists():
        print(f"FAIL  missing  {name}"); bad += 1; continue
    n = sum(1 for _ in open(p, encoding="utf-8")) - 1  # -1 header
    status = "OK" if n >= min_rows else f"FAIL  rows={n} < {min_rows}"
    if n < min_rows: bad += 1
    print(f"{status:12s} {name:55s} rows={n}")
print(f"\n{'ALL CHECKS PASSED' if bad == 0 else f'{bad} CHECK(S) FAILED'}")
sys.exit(0 if bad == 0 else 1)
