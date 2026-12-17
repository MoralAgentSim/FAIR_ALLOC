"""app_E1b_acceptance_trajectories.py — Learning 平均接受度轨迹（附录 S1 图）。

主文 Fig 3 只画 receiver HP；本图补画 acceptance（score_mean_logged，0–10）
随 macro-cycle 的轨迹，5 backbone × 7 condition。unprofiled 每 cycle 平均 4 决策，
MoRE 每 profile 1 决策。数据过滤与主文一致（main runs + GPT-4o MoRE 仅 gpt4o_more）。
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import app_common as A

CONDITION_ORDER = ["LLM-flat", "ReAct", "Reflexion",
                   "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal"]
BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
COND_COLORS = {"LLM-flat": "#B8C4CE", "ReAct": "#7E93A3", "Reflexion": "#485C6A",
               "MoRE–Selfish": "#5A524F", "MoRE–Kin": "#C25A3C",
               "MoRE–Reciprocal": "#2D7D6D", "MoRE–Universal": "#735EA8"}
COND_LS = {"LLM-flat": "-", "ReAct": "--", "Reflexion": "-.",
           "MoRE–Selfish": "-", "MoRE–Kin": "-", "MoRE–Reciprocal": "-", "MoRE–Universal": "-"}
COND_MK = {"LLM-flat": "o", "ReAct": "^", "Reflexion": "s",
           "MoRE–Selfish": "D", "MoRE–Kin": "v", "MoRE–Reciprocal": "P", "MoRE–Universal": "X"}


def load_and_aggregate() -> pd.DataFrame:
    dec = pd.read_csv(A.NORM / "learning_decisions.csv")
    runs = pd.read_csv(A.NORM / "runs.csv")
    main = runs[(runs["game"] == "learning") &
                (runs["experiment_family"].isin(["main_unprofiled", "main_profiled"])) &
                (runs["valid"] == True)].copy()
    is_extra = (main["backbone_family"] == "GPT-4o") & (main["harness"] == "MoRE") & \
               (main["run_id"] != "gpt4o_more")
    main = main[~is_extra]
    main_ids = set(main["run_id"])
    # learning_decisions 已含 denormalized 的 backbone_family/harness，无需 merge
    dec = dec[dec["run_id"].isin(main_ids)].copy()

    rows = []
    for (bb, harness), g in dec.groupby(["backbone_family", "harness"]):
        if harness == "MoRE":
            for prof, gp in g.groupby("allocator_profile"):
                cond = {"reproductive_selfish": "MoRE–Selfish", "kin_focused_moral": "MoRE–Kin",
                        "reciprocal_group_focused_moral": "MoRE–Reciprocal",
                        "universal_group_focused_moral": "MoRE–Universal"}[prof]
                cyc = gp.groupby("macro_cycle")["score_mean_logged"].mean()
                for c, v in cyc.items():
                    rows.append({"backbone_family": bb, "condition": cond, "macro_cycle": c,
                                 "acceptance": v})
        else:
            cond = {"LLM-flat": "LLM-flat", "ReAct": "ReAct", "Reflexion": "Reflexion"}[harness]
            cyc = g.groupby("macro_cycle")["score_mean_logged"].mean()
            for c, v in cyc.items():
                rows.append({"backbone_family": bb, "condition": cond, "macro_cycle": c,
                             "acceptance": v})
    return pd.DataFrame(rows)


def draw(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 5, figsize=(178 / 25.4, 46 / 25.4), sharey=True)
    for ax, bb in zip(axes, BACKBONE_ORDER):
        sub = df[df["backbone_family"] == bb]
        for cond in CONDITION_ORDER:
            s = sub[sub["condition"] == cond].sort_values("macro_cycle")
            ax.plot(s["macro_cycle"], s["acceptance"], color=COND_COLORS[cond],
                    ls=COND_LS[cond], marker=COND_MK[cond], markersize=2.5, lw=1.2,
                    label=cond if bb == "GPT-4o" else None)
        ax.set_title(bb, fontsize=7.5)
        ax.set_xticks([1, 5, 10])
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean stakeholder acceptance (0–10)", fontsize=7)
    axes[0].set_xlabel("Macro-cycle", fontsize=7)
    fig.legend(fontsize=6, ncol=7, loc="lower center", frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(A.FIG_DIR / f"app_S1_acceptance_trajectories.{ext}", bbox_inches="tight")
    print("wrote app_S1_acceptance_trajectories")


if __name__ == "__main__":
    df = load_and_aggregate()
    A.save_csv(df, "app_E1b_acceptance_trajectories.csv", sub="data")
    draw(df)
