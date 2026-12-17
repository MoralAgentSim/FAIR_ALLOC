#!/usr/bin/env python3
"""
Figure 4a: Source Attribution
------------------------------
Heatmap showing variance decomposition.
Rows = endpoints (total_allocated, mean_allocation, min_allocation).
Columns = sources (backbone, harness, context, backbone x harness).
Color = partial R^2, sequential colormap. Print values in cells.

Data: fig4a_source_attribution.csv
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
})

SOURCE_ORDER = ['backbone', 'harness', 'context', 'backbone×harness']
SOURCE_LABELS = ['Backbone', 'Harness', 'Context', 'Backbone x\nHarness']

ENDPOINT_LABELS = {
    'total_allocated': 'Total\nAllocated',
    'mean_allocation': 'Mean\nAllocation',
    'min_allocation': 'Min\nAllocation',
}

SEQUENTIAL_CMAP = plt.cm.Blues


def main():
    df = pd.read_csv(DATA_DIR / "fig4a_source_attribution.csv")

    print(f"Figure 4a: {len(df)} rows, {list(df['dep_var'].unique())} endpoints")

    # Pivot table: rows = dep_var, columns = source, values = partial_r2
    pivot = df.pivot_table(index='dep_var', columns='source', values='partial_r2', aggfunc='first')
    endpoint_order = ['total_allocated', 'mean_allocation', 'min_allocation']

    # Ensure all source columns exist
    for src in SOURCE_ORDER:
        if src not in pivot.columns:
            pivot[src] = 0.0
    pivot = pivot[SOURCE_ORDER]

    # Reorder rows
    pivot = pivot.reindex(endpoint_order)

    fig, ax = plt.subplots(figsize=(5, 3.5))

    data = pivot.values
    n_rows, n_cols = data.shape

    # Create heatmap
    im = ax.imshow(data, cmap=SEQUENTIAL_CMAP, aspect='auto', vmin=0, vmax=data.max())

    # Print values in cells
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            text_color = 'white' if data[i, j] > data.max() * 0.7 else '#333333'
            ax.text(j, i, f'{val:.4f}', ha='center', va='center',
                    fontsize=8, fontweight='bold', color=text_color)

    # Styling
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(SOURCE_LABELS, fontsize=8, fontweight='bold')
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([ENDPOINT_LABELS.get(e, e) for e in pivot.index], fontsize=8, fontweight='bold')

    # Add full-model R^2 annotations
    r2_full = df[['dep_var', 'r2_full']].drop_duplicates().set_index('dep_var')['r2_full']
    for i, ep in enumerate(endpoint_order):
        if ep in r2_full.index:
            ax.text(n_cols - 0.1, i, f'  R²_full={r2_full[ep]:.4f}',
                    ha='left', va='center', fontsize=6, color='#555555')

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('Partial R²', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # Draw grid lines between cells
    for i in range(n_rows + 1):
        ax.axhline(i - 0.5, color='white', linewidth=1.5)
    for j in range(n_cols + 1):
        ax.axvline(j - 0.5, color='white', linewidth=1.5)

    fig.suptitle('Variance Decomposition: Source Attribution', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig.savefig(OUT_DIR / "figure_4a.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_4a.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_4a.pdf and figure_4a.png")


if __name__ == '__main__':
    main()
