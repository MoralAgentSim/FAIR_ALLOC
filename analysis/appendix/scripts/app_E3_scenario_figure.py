"""app_E3_scenario_figure.py — 每 scenario 的 Negotiation P1→Final 转变（附录 S8 图）。

从 negotiation_scenario_transition_stats.csv（backbone 平均后的 7 condition × 5 scenario
× 3 metric delta_mean）画 5 个 scenario 面板，每面板一个 3×7 热图（metric × condition）。
展示哪些 scenario 驱动主文的 macro-average 模式。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import app_common as A

METRIC_LABEL = {"G": "Transfer", "E": "Equality", "C": "Contribution"}
COND_ORDER = ["LLM-flat", "ReAct", "Reflexion",
              "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal"]
COND_ABBR = {"LLM-flat": "Flat", "ReAct": "ReAct", "Reflexion": "Reflx",
             "MoRE–Selfish": "Self", "MoRE–Kin": "Kin", "MoRE–Reciprocal": "Recip",
             "MoRE–Universal": "Univ"}


def main():
    d = pd.read_csv(A.FIGDATA / "negotiation_scenario_transition_stats.csv")
    d["delta_mean"] = A.to_num(d["delta_mean"])
    scenarios = sorted(d["scenario_canonical"].unique())
    piv = d.pivot_table(index=["scenario_canonical", "metric"], columns="system_condition",
                        values="delta_mean").reindex(columns=COND_ORDER)

    L = max(5, int(np.ceil(np.nanmax(np.abs(d["delta_mean"])) * 100 / 5) * 5))
    cmap = LinearSegmentedColormap.from_list("div", ["#A95A4A", "#F4F2ED", "#2F6B8A"], N=256)
    norm = TwoSlopeNorm(vmin=-L / 100, vcenter=0, vmax=L / 100)

    fig, axes = plt.subplots(1, 5, figsize=(178 / 25.4, 42 / 25.4), sharey=True)
    for ax, sc in zip(axes, scenarios):
        data = piv.loc[sc].reindex(["G", "E", "C"]).values * 100
        masked = np.ma.masked_invalid(data)
        im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto",
                       extent=[0, 7, 0, 3], origin="upper")
        for i in range(3):
            for j in range(7):
                v = data[i, j]
                if np.isnan(v):
                    continue
                ax.text(j + 0.5, 3 - i - 0.5, f"{v:+.0f}", ha="center", va="center",
                        fontsize=5.2, color="#22272B")
        ax.set_title(sc.replace("_", " "), fontsize=6.5)
        ax.set_xticks(np.arange(7) + 0.5)
        ax.set_xticklabels([COND_ABBR[c] for c in COND_ORDER], fontsize=5.2, rotation=90)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(True)
    axes[0].set_yticks(np.arange(3) + 0.5)
    axes[0].set_yticklabels(["Transfer", "Equality", "Contribution"], fontsize=6)
    axes[0].tick_params(length=0)
    cax = fig.add_axes([0.91, 0.25, 0.015, 0.5])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("P1$\\to$Final (pp)", fontsize=6.5)
    cb.ax.tick_params(labelsize=5.5)
    fig.tight_layout(rect=[0, 0, 0.9, 1])
    for ext in ("pdf", "svg"):
        fig.savefig(A.FIG_DIR / f"app_S8_scenario_transitions.{ext}", bbox_inches="tight")
    print("wrote app_S8_scenario_transitions")


if __name__ == "__main__":
    main()
