"""app_G5_gate_figure.py — Gate 敏感性图（附录 S5 图）。

在 conformant Q_norm 上对 gate τ ∈ {0, 2.5, 5, 10%} 重判 enacted，
画"enacted 的 backbone×profile 数 vs gate"折线（含 per-profile 分组）。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import app_common as A
import app_q_profile as QP

GATES = [0.0, 0.025, 0.05, 0.10]
PROFILE_LABEL = {"kin_focused_moral": "Kin", "reciprocal_group_focused_moral": "Reciprocal",
                 "universal_group_focused_moral": "Universal", "reproductive_selfish": "Selfish"}
PROF_COLOR = {"kin_focused_moral": "#C25A3C", "reciprocal_group_focused_moral": "#2D7D6D",
              "universal_group_focused_moral": "#735EA8", "reproductive_selfish": "#5A524F"}


def main():
    q = QP.compute_profile_q()
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    for prof in QP.PROFILE_ORDER:
        sub = q[q["allocator_profile"] == prof]
        counts = [int((sub["raw_init"].fillna(0) > g).sum()) for g in GATES]
        ax.plot([g * 100 for g in GATES], counts, marker="o", markersize=4, lw=1.3,
                color=PROF_COLOR[prof], label=PROFILE_LABEL[prof])
    ax.plot([g * 100 for g in GATES], [len(q[q["raw_init"].fillna(0) > g]) for g in GATES],
            marker="s", markersize=5, lw=1.8, color="#22272B", label="All profiles")
    ax.set_xlabel("Enactment gate $\\tau$ (%)", fontsize=7.5)
    ax.set_ylabel("Cells passing gate", fontsize=7.5)
    ax.set_xticks([g * 100 for g in GATES])
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(A.FIG_DIR / f"app_S5_gate_sensitivity.{ext}", bbox_inches="tight")
    print("wrote app_S5_gate_sensitivity")


if __name__ == "__main__":
    main()
