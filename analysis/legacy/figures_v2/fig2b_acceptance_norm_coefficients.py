#!/usr/bin/env python3
"""
Figure 2b: Acceptance Norm Coefficients
----------------------------------------
Forest plot of standardized beta coefficients.
Rows = norms (E, C, W), x-axis = standardized beta.
Point estimate + 95% CI per game. Zero reference line.

Data: fig2b_acceptance_norm_coefficients.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# === CONFIG ===
DATA_DIR = Path("results/fairness_audit/04_figure_data")
OUT_DIR = Path("results/fairness_audit/05_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': '#FAFAF7',
    'figure.facecolor': 'white',
    'grid.color': '#D9DEE3',
    'grid.linewidth': 0.4,
})

NORM_COLORS = {
    'equality': '#2A7F9E',
    'contribution': '#C9822B',
    'worstoff': '#7568A6',
}

NORM_LABELS = {
    'equality': 'Equality',
    'contribution': 'Contribution',
    'worstoff': 'Worst-off',
}

GAME_COLORS = {
    'learning': '#5B9BD5',
    'negotiation': '#ED7D31',
}

GAME_OFFSETS = {'learning': -0.15, 'negotiation': 0.15}


def main():
    df = pd.read_csv(DATA_DIR / "fig2b_acceptance_norm_coefficients.csv")

    # We have coef_dA and se_dA for each (norm, game)
    # Spec says "standardized beta" and "forest plot"
    # Using coef_dA for acceptance (dA) as the main coefficient

    norms = df['norm'].unique()
    games = df['game'].unique()

    fig, ax = plt.subplots(figsize=(5, 3.5))

    y_pos = np.arange(len(norms))

    for game in games:
        offset = GAME_OFFSETS[game]
        for i, norm in enumerate(norms):
            row = df[(df['norm'] == norm) & (df['game'] == game)]
            if len(row) == 0:
                continue
            row = row.iloc[0]

            coef = row['coef_dA']
            se = row['se_dA']
            ci = 1.96 * se

            y = y_pos[i] + offset
            ax.errorbar(coef, y, xerr=ci, fmt='o', color=GAME_COLORS[game],
                        markersize=7, capsize=3, capthick=1.2, linewidth=1.5,
                        label=game.capitalize() if i == 0 else None, zorder=5)

    # Zero reference line
    ax.axvline(0, color='#555555', linewidth=0.8, linestyle='--', zorder=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([NORM_LABELS.get(n, n.capitalize()) for n in norms], fontsize=9, fontweight='bold')
    ax.set_xlabel('Standardized Beta (95% CI)', fontsize=9)
    ax.axhline(-0.5, color='#D9DEE3', linewidth=0.5)
    ax.axhline(len(norms) - 0.5, color='#D9DEE3', linewidth=0.5)
    ax.grid(True, axis='x', alpha=0.5)
    ax.set_axisbelow(True)

    # Dynamically size x-axis
    all_coefs = df['coef_dA'].values
    all_cis = 1.96 * df['se_dA'].values
    x_min = min(all_coefs - all_cis) - 0.05
    x_max = max(all_coefs + all_cis) + 0.05
    ax.set_xlim(x_min, x_max)

    # Legend
    legend = ax.legend(loc='lower right', fontsize=7, frameon=True,
                       facecolor='white', edgecolor='#D9DEE3')
    legend.get_frame().set_linewidth(0.5)

    fig.suptitle('Norm Coefficients on Acceptance', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig.savefig(OUT_DIR / "figure_2b.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_2b.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_2b.pdf and figure_2b.png")


if __name__ == '__main__':
    main()
