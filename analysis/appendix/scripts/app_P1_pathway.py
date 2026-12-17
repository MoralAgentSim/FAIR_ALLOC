"""app_P1_pathway.py — theory-of-change 流程图（matplotlib 手绘方框+箭头）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import app_common as A

STEPS = ["System configuration", "Allocation trajectory",
         "Audit detects hidden norm/recipient changes",
         "Developer revises prompt/harness/feedback interface",
         "Safer pilot evaluation", "Domain-specific stakeholder study"]

fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
x = 8
for i, s in enumerate(STEPS):
    w = 16 if i in (0, 1, 3, 4) else 18
    ax.add_patch(FancyBboxPatch((x, 42), w, 16, boxstyle="round,pad=0.6",
                                linewidth=1.1, edgecolor="#2F4858",
                                facecolor="#F4F2ED"))
    ax.text(x + w / 2, 50, s, ha="center", va="center", fontsize=7.2, wrap=True)
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((x + w, 50), (x + w + 4, 50),
                                     arrowstyle="-|>", mutation_scale=11,
                                     color="#2F4858", linewidth=1.1))
    x += w + 7
fig.savefig(A.FIG_DIR / "app_P1_pathway.pdf", bbox_inches="tight")
fig.savefig(A.FIG_DIR / "app_P1_pathway.svg", bbox_inches="tight")
print("wrote app_P1_pathway")
