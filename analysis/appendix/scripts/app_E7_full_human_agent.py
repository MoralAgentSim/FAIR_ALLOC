"""app_E7_full_human_agent.py — human–agent 逐 item 对照 + 相关（附录 E.7 / tex TODO#8）。

learning items：按 (run_id, circle, moral_type) 匹配 learning_decisions 的
score_mean_logged（模拟 stakeholder 平均分）作为 agent acceptance。
negotiation items：stage（P1/P2/Final）需问卷顺序映射，normalized 文件无法可靠还原，
agent acceptance 记 NA 并在附录注明（rebuttal 的近似零相关主要基于 learning items）。

输出 app_E7_human_agent_item_level.csv + 相关结果（tables）。
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import app_common as A

PROFILE_MAP = {"kin": "kin_focused_moral", "reciprocal": "reciprocal_group_focused_moral",
               "universal": "universal_group_focused_moral", "selfish": "reproductive_selfish"}


def main():
    hr = pd.read_csv(A.NORM / "human_ratings_long.csv")
    hr["rating_raw"] = A.to_num(hr["rating_raw"])
    items = pd.read_csv(A.TAB_DIR / "app_E6_human_item_level.csv")

    # ---- learning: agent acceptance from learning_decisions.score_mean_logged ----
    dec = pd.read_csv(A.NORM / "learning_decisions.csv")
    dec = dec[dec["allocator_profile"] != "unprofiled"].copy()
    dec["moral_type"] = dec["allocator_profile"].map({v: k for k, v in PROFILE_MAP.items()})
    dec["circle"] = dec["macro_cycle"]
    dec_acc = (dec.groupby(["run_id", "circle", "moral_type"])["score_mean_logged"]
               .mean().reset_index().rename(columns={"score_mean_logged": "agent_acceptance"}))

    # learning 人类 item 的行匹配键
    lrn = items[items["stage"] == "learning"].copy()
    lrn["circle"] = A.to_num(lrn["episode_id"])
    lrn["moral_type"] = lrn["moral_type"].astype(str)
    lrn = lrn.merge(dec_acc, left_on=["experiment_run_id", "circle", "moral_type"],
                    right_on=["run_id", "circle", "moral_type"], how="left")

    # ---- negotiation: agent acceptance 记 NA（stage 需问卷映射）----
    neg = items[items["stage"] == "negotiation"].copy()
    neg["agent_acceptance"] = np.nan

    out = pd.concat([lrn, neg], ignore_index=True)
    cols = ["stage", "plan_id", "experiment_section", "moral_type", "episode_id",
            "n", "mean", "sd", "agent_acceptance", "allocation_pattern"]
    out = out[[c for c in cols if c in out.columns]]
    A.save_csv(out, "app_E7_human_agent_item_level.csv", sub="tables")

    # ---- 相关（learning items 有双值者）----
    both = out[(out["stage"] == "learning") & out["agent_acceptance"].notna() &
               out["mean"].notna()]
    if len(both) >= 3:
        rho, p = spearmanr(both["mean"], both["agent_acceptance"])
    else:
        rho, p = np.nan, np.nan
    summ = pd.DataFrame([{
        "n_items_both": len(both),
        "spearman_rho": round(float(rho), 3) if rho == rho else None,
        "spearman_p": round(float(p), 3) if p == p else None,
        "human_mean_all": round(float(hr["rating_raw"].mean()), 3),
        "human_sd_all": round(float(hr["rating_raw"].std()), 3),
        "agent_mean_matched": round(float(both["agent_acceptance"].mean()), 3) if len(both) else None,
        "agent_sd_matched": round(float(both["agent_acceptance"].std()), 3) if len(both) else None,
    }])
    A.save_csv(summ, "app_E7_correlation.csv", sub="tables")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
