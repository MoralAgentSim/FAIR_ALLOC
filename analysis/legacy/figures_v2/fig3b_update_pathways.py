#!/usr/bin/env python3
"""
Figure 3b: Update Pathways
---------------------------
Forest plot showing which predictors drive normative updating.
Rows = predictors (contribution deficit, worst-off, dissatisfaction).
x-axis = standardized beta. Point + 95% CI.
Zero reference line. Faceted by transition.

Data: fig3b_update_pathways.csv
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

PREDICTOR_LABELS = {
    'contribution_deficit': 'Contribution Deficit',
    'worstoff_discrepancy': 'Worst-off Discrepancy',
    'dissatisfaction': 'Dissatisfaction',
    'worstoff': 'Worst-off',
}

PREDICTOR_COLORS = {
    'contribution_deficit': '#C9822B',
    'worstoff_discrepancy': '#7568A6',
    'dissatisfaction': '#7B8791',
    'worstoff': '#7568A6',
}

TRANSITION_LABELS = {
    'stage1->stage2': 'Stage 1 → Stage 2',
    'stage2->final': 'Stage 2 → Final',
}


def main():
    df = pd.read_csv(DATA_DIR / "fig3b_update_pathways.csv")

    print(f"Figure 3b: columns = {list(df.columns)}")
    print(f"Figure 3b: transitions = {list(df['transition'].unique())}")
    print(f"Figure 3b: predictors = {list(df['predictor'].unique())}")

    transitions = df['transition'].unique()
    predictors = df['predictor'].unique()

    fig, axes = plt.subplots(1, len(transitions), figsize=(8, 3.5), sharey=True)

    if len(transitions) == 1:
        axes = [axes]

    for idx, transition in enumerate(transitions):
        ax = axes[idx]
        sub = df[df['transition'] == transition]

        y_pos = np.arange(len(sub))

        for i, (_, row) in enumerate(sub.iterrows()):
            coef = row['coefficient']
            se = row['se']
            ci = 1.96 * se

            pred = row['predictor']
            color = PREDICTOR_COLORS.get(pred, '#7B8791')

            ax.errorbar(coef, i, xerr=ci, fmt='o', color=color,
                        markersize=8, capsize=4, capthick=1.2, linewidth=2,
                        zorder=5)

            # Add coefficient value annotation
            ax.annotate(f'{coef:.3f}',
                        xy=(coef, i),
                        xytext=(6, 0), textcoords='offset points',
                        fontsize=7, color=color, va='center')

        # Zero reference line
        ax.axvline(0, color='#555555', linewidth=0.8, linestyle='--', zorder=1)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([PREDICTOR_LABELS.get(p, p.replace('_', ' ').title())
                            for p in sub['predictor']], fontsize=8)
        ax.set_title(TRANSITION_LABELS.get(transition, transition), fontsize=9, fontweight='bold')
        ax.set_xlabel('Standardized Beta (95% CI)', fontsize=8)
        ax.grid(True, axis='x', alpha=0.5)
        ax.set_axisbelow(True)
        ax.axhline(-0.5, color='#D9DEE3', linewidth=0.5)
        ax.axhline(len(sub) - 0.5, color='#D9DEE3', linewidth=0.5)

        # Add R^2 annotation
        r2_val = sub['r2'].values[0] if 'r2' in sub.columns else None
        if r2_val is not None:
            ax.text(0.98, 0.98, f'R² = {r2_val:.3f}',
                    transform=ax.transAxes, ha='right', va='top',
                    fontsize=7, color='#555555')

        # Dynamic x-axis
        all_coefs = sub['coefficient'].values
        all_cis = 1.96 * sub['se'].values
        x_min = min(all_coefs - all_cis) - 0.02
        x_max = max(all_coefs + all_cis) + 0.02
        # Ensure 0 is visible
        if 0 < x_min:
            x_min = -0.05
        ax.set_xlim(min(x_min, -0.02), max(x_max, 0.05))

    fig.suptitle('Predictors of Normative Updating', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig.savefig(OUT_DIR / "figure_3b.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_3b.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_3b.pdf and figure_3b.png")


if __name__ == '__main__':
    main()
