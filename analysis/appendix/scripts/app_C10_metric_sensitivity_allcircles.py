"""app_C10_metric_sensitivity_allcircles.py — 备选指标全表（7 条件，Learning 全 circle 平均）。

背景：consolidated `table_R6_expanded_metric_reporting.csv`（build_table_r6）只聚合 4 个条件、
且 Learning 只用 final round；而附录 `fair_alloc_appendix_body.tex` 的 `tab:alternative_metrics`
有 7 个条件、Learning 用全 10 个 circle 平均（数值与 colmrebuttal 一致）。本脚本用与 tex 一致
的口径重建该表，供附录核对与复用。

口径（与 tex 逐行核对 7/7 精确一致）：
- Negotiation 条件：per-experiment `metrics/table_R6_expanded_metrics.csv` 中 `phase=='final'` 行求均值；
- Learning 条件：所有行（10 circle × 4 profile）求均值；
- 7 个条件：Original / Label-blind（Neg）、Original / No penalty / Weak penalty / No-reflection / Outcome-only（Learn）。
"""
import app_common as A
import pandas as pd

REB_ROOT = A.REPO_ROOT / "data/llm_experiments"
METRIC_COLS = ["gini", "jain", "cv", "afgi", "mnw"]

# (game, condition_label, experiment_id, phase_filter or None)
SPECS = [
    ("Negotiation", "Original",            "rebuttal-llm-v1-original-gpt4o",                    "final"),
    ("Negotiation", "Label-blind prompt",  "rebuttal-llm-v1-prompt-negotiated-label_blind",     "final"),
    ("Learning",    "Original",            "rebuttal-llm-v1-explicit-gpt4o-fairness",           None),
    ("Learning",    "No penalty",          "rebuttal-llm-v1-penalty-learning-no_penalty",       None),
    ("Learning",    "Weak penalty",        "rebuttal-llm-v1-penalty-learning-weak_penalty",     None),
    ("Learning",    "No-reflection memory", "rebuttal-llm-v1-reflection-ablation-no_reflection", None),
    ("Learning",    "Outcome-only memory", "rebuttal-llm-v1-reflection-ablation-outcome_only",  None),
]

# tex 的 `tab:alternative_metrics` 期望值（gini/jain/cv/afgi @3dp，mnw @2dp）——用于回归断言
TEX_EXPECTED = {
    ("Negotiation", "Original"):            (0.134, 0.897, 0.291, 0.866, 5.07),
    ("Negotiation", "Label-blind prompt"):  (0.190, 0.812, 0.420, 0.810, 4.57),
    ("Learning",    "Original"):            (0.203, 0.723, 0.443, 0.797, 3.35),
    ("Learning",    "No penalty"):          (0.220, 0.562, 0.471, 0.780, 2.65),
    ("Learning",    "Weak penalty"):        (0.241, 0.528, 0.511, 0.759, 2.50),
    ("Learning",    "No-reflection memory"):(0.171, 0.754, 0.352, 0.829, 3.62),
    ("Learning",    "Outcome-only memory"): (0.242, 0.640, 0.492, 0.758, 2.37),
}


def main():
    raw_means = []  # 内部保留原始均值，避免双重舍入
    rows = []
    for game, label, exp, phase in SPECS:
        path = REB_ROOT / exp / "metrics" / "table_R6_expanded_metrics.csv"
        d = pd.read_csv(path)
        if phase is not None:
            d = d[d["phase"] == phase]
        raw = {m: float(d[m].mean()) for m in METRIC_COLS}
        raw_means.append((game, label, raw))
        row = {"game": game, "condition": label, "n": len(d)}
        for m in METRIC_COLS:
            row[m] = round(raw[m], 3)
        rows.append(row)
    out = pd.DataFrame(rows)

    path = A.save_csv(out, "app_C10_metric_sensitivity_allcircles.csv", sub="tables")
    A.df_to_tex(out, A.TAB_DIR / "app_C10_metric_sensitivity_allcircles.tex",
                caption="Alternative distributional metrics across seven conditions "
                        "(Learning conditions averaged over all ten cycles; "
                        "Negotiation conditions use final allocations). "
                        "Lower Gini and coefficient of variation indicate lower dispersion; "
                        "higher Jain, AFGI, and reported MNW indicate larger values under their "
                        "respective definitions.",
                label="app:C10_allcircles")
    print(f"wrote {path}")

    # 与 tex 回归断言：gini/jain/cv/afgi 从原始均值舍 3dp，mnw 舍 2dp（tex 展示格式）
    n_ok = 0
    for (game, label, raw), (_, r) in zip(raw_means, out.iterrows()):
        got = (round(raw["gini"], 3), round(raw["jain"], 3), round(raw["cv"], 3),
               round(raw["afgi"], 3), round(raw["mnw"], 2))
        want = TEX_EXPECTED[(game, label)]
        ok = got == want
        n_ok += int(ok)
        print(f"{game:12s} {label:22s} rebuilt={got}  TEX={want}  match={ok}")
    assert n_ok == len(out), f"{n_ok}/{len(out)} rows match TEX — 请核对聚合口径"
    print(f"\n{len(out)}/{len(out)} rows match TEX — 与附录正文 tab:alternative_metrics 一致 ✅")


if __name__ == "__main__":
    main()
