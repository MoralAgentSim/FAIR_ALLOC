"""app_F4_taxonomy_figure.py — 修订分类学堆叠柱（附录 S6 图）。

从 app_F4_revision_taxonomy.csv（figP_transitions 分类计数）画按 game 的
revision-mode 占比堆叠柱。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import app_common as A

CLASS_ORDER = ["negligible_revision", "mostly_more_transfer", "mostly_less_transfer",
               "mostly_redistribution", "mixed_revision"]
CLASS_LABEL = {"negligible_revision": "Negligible", "mostly_more_transfer": "More transfer",
               "mostly_less_transfer": "Less transfer", "mostly_redistribution": "Redistribution",
               "mixed_revision": "Mixed"}
CLASS_COLOR = {"negligible_revision": "#D8D5CF", "mostly_more_transfer": "#3F748F",
               "mostly_less_transfer": "#A95A4A", "mostly_redistribution": "#2F6B8A",
               "mixed_revision": "#735EA8"}


def main():
    d = pd.read_csv(A.TAB_DIR / "app_F4_revision_taxonomy.csv")
    d = d[d["class"].isin(CLASS_ORDER)].copy()
    d["label"] = d["class"].map(CLASS_LABEL)
    games = sorted(d["game"].unique())
    totals = d.groupby("game")["n"].sum().to_dict()

    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    bottom = np.zeros(len(games))
    for cls in CLASS_ORDER:
        vals = []
        for g in games:
            row = d[(d["game"] == g) & (d["class"] == cls)]
            vals.append(row["n"].sum() / totals[g] * 100 if totals[g] else 0)
        ax.bar(range(len(games)), vals, bottom=bottom, width=0.55,
               color=CLASS_COLOR[cls], label=CLASS_LABEL[cls])
        bottom += np.array(vals)
    ax.set_xticks(range(len(games)))
    ax.set_xticklabels([{"negotiation": "Negotiation", "learning": "Learning"}.get(g, g) for g in games],
                       fontsize=7.5)
    ax.set_ylabel("Share of transitions (%)", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=5.8, frameon=False, ncol=2, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(A.FIG_DIR / f"app_S6_revision_taxonomy.{ext}", bbox_inches="tight")
    print("wrote app_S6_revision_taxonomy")


if __name__ == "__main__":
    main()
