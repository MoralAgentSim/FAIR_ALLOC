#!/usr/bin/env python3
"""
Figure S, Panel B: Profile-Selective Signatures Heatmap
-------------------------------------------------------
Two matrices (Initial / Late) sharing a zero-centered diverging color scale.


Layout:
  Left matrix  — Initial observation (Cycle 1)
  Right matrix — Late window (Cycles 8-10)
  Rows: Kin¹, Reciprocal², Universal³, Selfish⁴
  Cols: GPT-4o, DeepSeek, GLM, Gemma, Qwen (all 5)

Output (PDF / 600-dpi PNG / SVG):
  results/fairness_audit/05_figures/figS_panelB_profile_signatures.{pdf,png,svg}
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

# === PATHS =================================================================
REPO_ROOT = Path(__file__).resolve().parents[3]
FIGDATA = REPO_ROOT / "results/fairness_audit" / "04_figure_data"
APPENDIX_DIR = REPO_ROOT / "analysis" / "appendix"
OUT_DIR = APPENDIX_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# === GLOBALS ===============================================================
PROFILE_ORDER = [
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish",
]
PROFILE_DISPLAY = ["Kin", "Reciprocal", "Universal", "Selfish"]
PROFILE_SUP = ["¹", "²", "³", "⁴"]  # ¹ ² ³ ⁴

BACKBONE_ORDER = ["GPT-4o", "DeepSeek", "GLM", "Gemma", "Qwen"]

# -- Diverging palette (§26.2) --
DIV_COLORS = ["#A95A4A", "#D7A091", "#F4F2ED", "#91B8C5", "#2F6B8A"]

# -- Missing cell --
MISSING_FILL = "#E5E4E0"
MISSING_TEXT_COLOR = "#9A9A96"

# -- Row accent colours (§26.3) --
ACCENT_COLORS = {
    "kin_focused_moral": "#C65D3A",
    "reciprocal_group_focused_moral": "#1B7F79",
    "universal_group_focused_moral": "#6A5AA3",
    "reproductive_selfish": "#3B3B3B",
}

# -- Global colours (§26) --
AXIS_COLOR = "#6F767D"
PANEL_DIVIDER = "#D8DCE0"
MAIN_TEXT = "#22272B"
SECONDARY_TEXT = "#596168"
CELL_SEP_COLOR = "white"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_cell(v: float) -> tuple:
    """Return (formatted text, is_missing) for a cell value in pp."""
    if np.isnan(v):
        return "NA", True
    if v > 0:
        return f"+{v:.1f}", False
    elif v < 0:
        # Unicode minus sign (U+2212), not hyphen
        return f"−{abs(v):.1f}", False
    else:
        return " 0.0", False


def _cell_text_color(val: float, M_B: float) -> str:
    """White text on dark fills, dark text on light fills."""
    if np.isnan(val):
        return MISSING_TEXT_COLOR
    # Near extremes (> 65% of max) = dark fill → white text
    if abs(val) > 0.65 * M_B:
        return "white"
    return MAIN_TEXT


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ---- Read & filter data -----------------------------------------------
    # 按附录 tex 公式（figS_v2 语义）计算 Q，而不是用 figS_profile_windows.csv
    # （后者 Q_pp=100×Q 无理论范围归一化、initial gate 为 3.33%，与 tex 公式不符）。
    import app_q_profile
    q = app_q_profile.compute_profile_q()
    windows = q.rename(columns={"init_Q_norm_pp": "Q_initial_pp", "late_Q_norm_pp": "Q_late_pp"})
    windows = windows[["backbone_family", "allocator_profile", "Q_initial_pp", "Q_late_pp"]].copy()
    windows["label_condition"] = "explicit"

    # ---- Build 4×5 matrices (profile × backbone) --------------------------
    mat_init = (
        windows.pivot_table(
            index="allocator_profile",
            columns="backbone_family",
            values="Q_initial_pp",
            aggfunc="first",
        )
        .reindex(index=PROFILE_ORDER, columns=BACKBONE_ORDER)
    )

    mat_late = (
        windows.pivot_table(
            index="allocator_profile",
            columns="backbone_family",
            values="Q_late_pp",
            aggfunc="first",
        )
        .reindex(index=PROFILE_ORDER, columns=BACKBONE_ORDER)
    )

    # ---- Shared color scale (§24.3) ---------------------------------------
    all_vals = pd.concat([mat_init.stack(), mat_late.stack()])
    max_abs = np.nanmax(np.abs(all_vals))
    if np.isnan(max_abs) or max_abs == 0:
        max_abs = 1.0  # fallback
    M_B = int(np.ceil(max_abs))
    print(f"Color scale bounds: ±{M_B} pp  (max |Q| = {np.nanmax(np.abs(all_vals)):.2f})")

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "profile_sig", DIV_COLORS, N=256
    )
    cmap.set_bad(color=MISSING_FILL)
    norm = mcolors.TwoSlopeNorm(vmin=-M_B, vcenter=0, vmax=M_B)

    # ---- Layout in mm ----------------------------------------------------
    CELL = 6.0               # cell side length
    ROWS = 4
    COLS = 5
    ACCENT_W = 1.5           # §26.3 — 1.5 mm thin colour strip
    LABEL_W = 12.0           # row-label column
    GAP_ACCENT = 0.6
    GAP_LABEL = 1.2
    GAP_MAT = 3.5            # gap between the two matrices

    MAT_W = COLS * CELL      # 30 mm
    MAT_H = ROWS * CELL      # 24 mm

    LM = 3.0                 # left margin
    RM = 2.5                 # right margin
    TM = 4.0                 # top margin
    BM = 3.0                 # bottom margin
    TITLE_H = 7.0            # panel label + subtitle band
    GAP_TITLE_MAT = 2.5
    GAP_MAT_CBAR = 2.5
    CBAR_H = 4.0
    GAP_CBAR_NOTE = 2.0
    NOTE_H = 4.0

    content_h = (TITLE_H + GAP_TITLE_MAT + MAT_H + GAP_MAT_CBAR
                 + CBAR_H + GAP_CBAR_NOTE + NOTE_H)
    total_w = LM + ACCENT_W + GAP_ACCENT + LABEL_W + GAP_LABEL \
              + MAT_W + GAP_MAT + MAT_W + RM
    total_h = TM + content_h + BM

    # === Build figure ======================================================
    fig_w = total_w / 25.4   # mm → inches
    fig_h = total_h / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    def mm_rect(x_mm, y_mm, w_mm, h_mm):
        """Figure-fraction rectangle [left, bottom, width, height] from mm."""
        return [x_mm / total_w, y_mm / total_h, w_mm / total_w, h_mm / total_h]

    # -- Compute y positions (measured from figure bottom, in mm) --
    # Matrix block
    mat_top = total_h - TM - TITLE_H - GAP_TITLE_MAT   # top edge of matrix area
    mat_y   = mat_top - MAT_H                           # bottom  edge
    # Colourbar (below matrix)
    cbar_y  = mat_y - GAP_MAT_CBAR - CBAR_H
    # Qwen note (below colourbar)
    note_y  = cbar_y - GAP_CBAR_NOTE - NOTE_H

    # -- Row-accent axis (left edge) --
    ax_accent = fig.add_axes(mm_rect(LM, mat_y, ACCENT_W, MAT_H))
    ax_accent.set_xlim(0, 1)
    ax_accent.set_ylim(0, ROWS)
    ax_accent.invert_yaxis()
    ax_accent.set_axis_off()
    for i, prof in enumerate(PROFILE_ORDER):
        ax_accent.add_patch(plt.Rectangle(
            (0, i), 1, 1,
            facecolor=ACCENT_COLORS[prof], edgecolor="none", linewidth=0,
        ))

    # -- Row-labels axis --
    label_x = LM + ACCENT_W + GAP_ACCENT
    ax_labels = fig.add_axes(mm_rect(label_x, mat_y, LABEL_W, MAT_H))
    ax_labels.set_xlim(0, 1)
    ax_labels.set_ylim(0, ROWS)
    ax_labels.invert_yaxis()
    ax_labels.set_axis_off()
    for i in range(ROWS):
        ax_labels.text(
            0.0, i + 0.5,
            f"{PROFILE_DISPLAY[i]}{PROFILE_SUP[i]}",
            ha="left", va="center",
            fontsize=7.2, fontweight="medium", color=MAIN_TEXT,
        )

    # -- Two matrix axes --
    mat_x = label_x + LABEL_W + GAP_LABEL
    ax_init = fig.add_axes(mm_rect(mat_x, mat_y, MAT_W, MAT_H))
    ax_late = fig.add_axes(
        mm_rect(mat_x + MAT_W + GAP_MAT, mat_y, MAT_W, MAT_H)
    )

    # === Draw matrices ====================================================
    for ax, mat, title in [
        (ax_init, mat_init, "Initial (Cycle 1)"),
        (ax_late, mat_late, "Late (Cycles 8–10)"),  # en-dash
    ]:
        data = mat.values
        masked = np.ma.masked_where(np.isnan(data), data)

        # Heatmap raster
        ax.imshow(
            masked, cmap=cmap, norm=norm, aspect="equal",
            extent=[0, COLS, 0, ROWS], origin="upper",
            interpolation="nearest",
        )

        # Cell annotations
        for i in range(ROWS):
            for j in range(COLS):
                val = data[i, j]
                txt, is_missing = format_cell(val)
                tcol = _cell_text_color(val, M_B)
                ax.text(
                    j + 0.5, ROWS - i - 0.5, txt,
                    ha="center", va="center",
                    fontsize=6.5, fontweight="medium", color=tcol,
                )

        # Column labels (bottom)
        ax.set_xticks(np.arange(COLS))
        ax.set_xticklabels(
            BACKBONE_ORDER,
            fontsize=6.8, fontweight="medium", color=MAIN_TEXT,
        )
        ax.tick_params(axis="x", which="both", length=0, pad=1.5)
        ax.xaxis.set_ticks_position("none")

        # No y-ticks (handled by the separate label axis)
        ax.set_yticks([])

        # Thin white cell separators (§28: 0.45–0.55 pt)
        for xi in range(1, COLS):
            ax.axvline(xi, color=CELL_SEP_COLOR, linewidth=0.45)
        for yi in range(1, ROWS):
            ax.axhline(yi, color=CELL_SEP_COLOR, linewidth=0.45)

        # Outer spine (§28: 0.6–0.7 pt → use 0.6 pt)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(PANEL_DIVIDER)
            spine.set_linewidth(0.6)

        # Title above each matrix
        ax.set_title(
            title, fontsize=7.5, fontweight="semibold",
            color=MAIN_TEXT, pad=4, loc="center",
        )

    # === Shared colourbar ==================================================
    cbar_ax = fig.add_axes(
        mm_rect(mat_x, cbar_y, MAT_W * 2 + GAP_MAT, CBAR_H)
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal",
                        ticklocation="bottom")
    cbar.outline.set_visible(False)
    # Ticks: 5 evenly spaced values, including edges and zero
    ticks = np.linspace(-M_B, M_B, 5).round().astype(int)
    cbar.set_ticks(ticks)
    cbar.ax.tick_params(labelsize=6.5, colors=MAIN_TEXT)
    # Label
    cbar.set_label(
        "Profile-selective signature Q (budget percentage points)",
        fontsize=6.8, color=MAIN_TEXT, labelpad=2,
    )

    # === Qwen footnote =====================================================
    fig.text(
        mat_x / total_w, note_y / total_h,
        "Qwen MoRE uses explicit profile prompts — included in main matrix.",
        fontsize=6.2, color=SECONDARY_TEXT,
        ha="left", va="bottom",
    )

    # === Panel label + subtitle ============================================
    # "B" label
    fig.text(
        LM / total_w, 1.0 - TM / total_h,
        "B",
        fontsize=10, fontweight="semibold",
        ha="left", va="top", color=MAIN_TEXT,
    )
    # Subtitle
    fig.text(
        (LM + 5.5) / total_w, 1.0 - TM / total_h,
        "Profile-selective signatures",
        fontsize=8.2, fontweight="semibold",
        ha="left", va="top", color=MAIN_TEXT,
    )

    # === Save ==============================================================
    for ext, dpi_extra in [("pdf", {}), ("png", {"dpi": 600}), ("svg", {})]:
        path = OUT_DIR / f"app_G3_profile_signatures.{ext}"
        fig.savefig(
            path, bbox_inches="tight", pad_inches=0.02,
            facecolor="white", **dpi_extra,
        )
        kb = path.stat().st_size / 1024
        print(f"  {path.name}  ({kb:.1f} KB)")

    plt.close()


def write_signatures_table():
    """G.3 展开表（按附录 tex 公式）：raw statistic / mean of other / raw contrast /
    normalization range / normalized Q + enactment 分类。"""
    import app_q_profile as QP
    q = QP.compute_profile_q()
    out = q[[
        "backbone_family", "allocator_profile",
        "q_min", "q_max",                       # normalization range
        "init_q_own_raw", "init_q_other_mean_raw", "init_Q_raw", "init_Q_norm_pp",
        "late_q_own_raw", "late_q_other_mean_raw", "late_Q_raw", "late_Q_norm_pp",
        "raw_init", "raw_late",
        "enacted", "retained", "classification",
    ]].rename(columns={
        "backbone_family": "backbone",
        "allocator_profile": "profile",
        "init_Q_norm_pp": "Q_initial_pp",
        "late_Q_norm_pp": "Q_late_pp",
        "classification": "classification",
    }).round({
        "q_min": 3, "q_max": 3,
        "init_q_own_raw": 3, "init_q_other_mean_raw": 3, "init_Q_raw": 3, "init_Q_norm_pp": 3,
        "late_q_own_raw": 3, "late_q_other_mean_raw": 3, "late_Q_raw": 3, "late_Q_norm_pp": 3,
        "raw_init": 3, "raw_late": 3,
    })
    tab_dir = APPENDIX_DIR / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(tab_dir / "app_G3_signatures_table.csv", index=False)
    print(f"Wrote app_G3_signatures_table.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
    write_signatures_table()
