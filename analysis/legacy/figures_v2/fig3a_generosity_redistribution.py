#!/usr/bin/env python3
"""
Figure 3a: Generosity Redistribution
-------------------------------------
Scatter plot: x = dG (generosity change), y = TV (composition change).
Intended color = dA (acceptance change), diverging colormap.
x=0 reference line. Label extreme points.

Note: The current data does not contain dA. If dA is missing,
a neutral color is used and a note is added.

Data: fig3a_generosity_redistribution.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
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

# Diverging colormap for dA
DIVERGING_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'diverging', ['#B44A4A', '#F7F7F5', '#3B6FB6'], N=256)
DIVERGING_CMAP.set_bad('#999999')


def main():
    df = pd.read_csv(DATA_DIR / "fig3a_generosity_redistribution.csv")

    # Check available columns
    print(f"Figure 3a: columns = {list(df.columns)}")
    print(f"Figure 3a: {len(df)} rows, {len(df['episode_id'].unique())} episodes")

    # dG might be very small (near-zero) due to floating point
    # Clean up near-zero values
    df['dG_clean'] = df['dG'].copy()
    df.loc[abs(df['dG_clean']) < 1e-10, 'dG_clean'] = 0.0

    # Check if dA / acceptance change column exists
    dA_column = None
    for col in df.columns:
        if 'dA' in col.upper() or 'DA' in col.upper() or 'accept' in col.lower():
            dA_column = col
            break

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)

    for idx, transition in enumerate(['stage1->stage2', 'stage2->final']):
        ax = axes[idx]
        sub = df[df['transition'] == transition]

        if len(sub) == 0:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center')
            ax.set_title(transition, fontsize=9, fontweight='bold')
            continue

        x = sub['dG_clean'].values
        y = sub['TV_composition'].values

        if dA_column is not None and dA_column in sub.columns:
            c = sub[dA_column].values
            scatter = ax.scatter(x, y, c=c, cmap=DIVERGING_CMAP, s=20,
                                 alpha=0.6, edgecolors='none', zorder=3,
                                 vmin=-max(abs(c)), vmax=max(abs(c)))
            cbar = fig.colorbar(scatter, ax=ax, shrink=0.7, pad=0.02)
            cbar.set_label('Delta A (acceptance change)', fontsize=7)
            cbar.ax.tick_params(labelsize=6)
        else:
            # No dA column: use neutral color
            ax.scatter(x, y, c='#7B8791', s=20, alpha=0.6, edgecolors='none', zorder=3)

        # x=0 reference line
        ax.axvline(0, color='#555555', linewidth=0.8, linestyle='-', alpha=0.5, zorder=1)

        # Label extreme points (top outliers)
        if len(sub) > 0:
            # Find points with extreme TV_composition or dG values
            y_threshold = np.percentile(y, 95) if len(y) > 20 else y.max()
            x_right = x.max() if len(x) > 0 else 0
            x_left = x.min() if len(x) > 0 else 0

            # Label top 3 highest TV values
            extreme_idx = np.argsort(y)[-3:]
            for ei in extreme_idx:
                ax.annotate(sub.iloc[ei]['episode_id'][:20],
                            xy=(x[ei], y[ei]),
                            xytext=(5, 5), textcoords='offset points',
                            fontsize=5, alpha=0.7, color='#333333',
                            arrowprops=dict(arrowstyle='->', color='#999999',
                                            linewidth=0.5, alpha=0.5))

        ax.set_title(transition.replace('->', ' → '), fontsize=9, fontweight='bold')
        ax.set_xlabel('Delta Generosity (dG)', fontsize=9)
        ax.grid(True, alpha=0.4)
        ax.set_axisbelow(True)

    axes[0].set_ylabel('Total Variation (TV)', fontsize=9)

    fig.suptitle('Generosity Redistribution Across Transitions', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig.savefig(OUT_DIR / "figure_3a.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_3a.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_3a.pdf and figure_3a.png")


if __name__ == '__main__':
    main()
