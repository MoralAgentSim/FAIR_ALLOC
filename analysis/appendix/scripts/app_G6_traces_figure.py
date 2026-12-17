"""app_G6_traces_figure.py — 跨 backbone 同 profile 的 Q 轨迹（附录 S7 图）。

4 面板（每 profile 一图），每面板 5 条线 = 5 backbone 的 Q_norm_pp 随 cycle 1–10，
直观展示"同 prompt 不同 backbone 行为分叉"。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import app_common as A
import app_q_profile as QP

PROFILE_LABEL = {"kin_focused_moral": "Kin", "reciprocal_group_focused_moral": "Reciprocal",
                 "universal_group_focused_moral": "Universal", "reproductive_selfish": "Selfish"}
BB_COLOR = {"GPT-4o": "#4477AA", "Qwen": "#CCBB44", "DeepSeek": "#AA3377",
            "GLM": "#66CCEE", "Gemma": "#228833"}
BB_MARK = {"GPT-4o": "o", "Qwen": "^", "DeepSeek": "s", "GLM": "D", "Gemma": "v"}


def main():
    c = QP.compute_profile_q_cycles()
    fig, axes = plt.subplots(2, 2, figsize=(178 / 25.4, 110 / 25.4), sharey=True)
    for ax, prof in zip(axes.ravel(), QP.PROFILE_ORDER):
        sub = c[c["allocator_profile"] == prof]
        for bb in A.BACKBONE_ORDER:
            s = sub[sub["backbone_family"] == bb].sort_values("macro_cycle")
            if s.empty:
                continue
            ax.plot(s["macro_cycle"], s["Q_norm_pp"], color=BB_COLOR[bb], marker=BB_MARK[bb],
                    markersize=2.5, lw=1.0, label=bb)
        ax.axhline(5.0, color="#9AA0A6", ls=":", lw=0.8)
        ax.axhline(0.0, color="#C5C8CC", lw=0.8)
        ax.set_title(PROFILE_LABEL[prof], fontsize=7.5)
        ax.set_xticks([1, 5, 10])
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat:
        ax.set_xlabel("Macro-cycle", fontsize=6.5)
    axes[0][0].set_ylabel("$Q^{\\mathrm{norm}}$ (pp)", fontsize=7)
    # 用单个 panel 的 handles/labels 显式构建 legend，避免 fig.legend() 把
    # 4 个 panel 的 20 条线都收进去导致重复 5 次
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, ncol=5, loc="lower center",
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(A.FIG_DIR / f"app_S7_cross_backbone_traces.{ext}", bbox_inches="tight")
    print("wrote app_S7_cross_backbone_traces")


if __name__ == "__main__":
    main()
