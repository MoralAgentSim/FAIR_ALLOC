#!/usr/bin/env python3
"""
Figure 4b: Harness Contrasts
-----------------------------
Dot-whisker plot: y-axis = endpoint x contrast (game|harness|metric).
Large dot = pooled median, thick line = 95% CI.
Small translucent dots = matched cell effects (if per-cell data available).
Zero effect line. Harness distinguished by marker shape.

Data: fig4b_harness_contrasts.csv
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

HARNESS_MARKERS = {
    'ReAct': 'o',
    'Reflexion': 's',
    'MoRE': 'D',
    'LLM-flat': '^',
}

GAME_COLORS = {
    'learning': '#5B9BD5',
    'negotiation': '#ED7D31',
}

METRIC_LABELS = {
    'allocation_sum': 'Allocation Sum',
    'total_allocated': 'Total Allocated',
    'mean_allocation': 'Mean Allocation',
    'min_allocation': 'Min Allocation',
}


def main():
    df = pd.read_csv(DATA_DIR / "fig4b_harness_contrasts.csv")

    print(f"Figure 4b: {len(df)} rows")
    print(f"Figure 4b: harnesses = {list(df['harness'].unique())}")
    print(f"Figure 4b: metrics = {list(df['metric'].unique())}")
    print(f"Figure 4b: games = {list(df['game'].unique())}")

    # Filter to overall rows (not per-cell) — those with allocator_profile NaN
    # The data has both pooled and per-cell rows; we want pooled rows
    pooled = df[df['allocator_profile'].isna()].copy()
    per_cell = df[df['allocator_profile'].notna()].copy()

    print(f"  Pooled rows: {len(pooled)}, Per-cell rows: {len(per_cell)}")

    fig, ax = plt.subplots(figsize=(6, 4))

    # Build y-axis labels from (game, harness, metric) combinations
    # Sort by game then metric then harness
    pooled['y_label'] = pooled.apply(
        lambda r: f"{r['game'].capitalize()}\n{METRIC_LABELS.get(r['metric'], r['metric'])}",
        axis=1)

    # Get unique y positions
    y_groups = pooled.groupby(['game', 'metric'])['harness'].unique()
    y_positions = {}
    current_y = 0

    # Build a grid: each (game, metric) is a group, harnesses within
    y_ticks = []
    y_tick_labels = []
    y_centers = {}

    # This handles duplicates (same y_label for both harnesses within a game/metric)
    pooled_unique = pooled.drop_duplicates(subset=['game', 'harness', 'metric']).copy()

    # Group by game + metric
    grouped = pooled_unique.groupby(['game', 'metric'])
    y_pos = 0
    y_tick_info = []

    for (game, metric), group in sorted(grouped, key=lambda x: (x[0], x[1])):
        group_label = f"{game.capitalize()} - {METRIC_LABELS.get(metric, metric)}"
        n_harnesses = len(group)
        for idx, (_, row) in enumerate(group.iterrows()):
            harness = row['harness']
            median = row['delta_median']
            ci_low = row['ci_low']
            ci_high = row['ci_high']
            n_cells = row['n_cells']

            marker = HARNESS_MARKERS.get(harness, 'o')
            color = GAME_COLORS.get(game, '#7B8791')
            y_pos_val = y_pos + idx * 0.35

            # Pooled effect (large dot + thick CI line)
            ax.errorbar(median, y_pos_val, xerr=[[median - ci_low], [ci_high - median]],
                        fmt=marker, color=color, markersize=10,
                        markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.8,
                        capsize=4, capthick=1.5, linewidth=2.5, zorder=5)

            # Add per-cell matched effects if available
            cell_data = per_cell[(per_cell['game'] == game) &
                                 (per_cell['harness'] == harness) &
                                 (per_cell['metric'] == metric)]
            if len(cell_data) > 0:
                cell_medians = cell_data['delta_median'].values
                # Jitter y slightly for each cell effect
                for ci, cm in enumerate(cell_medians):
                    jitter = (ci - len(cell_medians) / 2) * 0.08
                    ax.plot(cm, y_pos_val + jitter, marker=marker, markersize=4,
                            color=color, alpha=0.3, markeredgecolor='none', zorder=3)

            # Store tick
            y_tick_info.append((y_pos_val, f"{harness}", game))

        y_pos += 1.0  # space between groups

    # Zero effect line
    ax.axvline(0, color='#555555', linewidth=0.8, linestyle='--', zorder=1)

    # Group labels (secondary y-axis or colored bands)
    # Add subtle background bands per (game, metric) group
    current_y = 0
    for (game, metric), group in sorted(grouped, key=lambda x: (x[0], x[1])):
        n = len(group)
        group_center = current_y + (n - 1) * 0.35 / 2
        # Add group label to the right
        label = f"{game.capitalize()}: {METRIC_LABELS.get(metric, metric)}"
        ax.annotate(label, xy=(1.02, group_center), xycoords=('axes fraction', 'data'),
                    fontsize=6, color='#555555', ha='left', va='center',
                    fontweight='bold')
        current_y += 1.0

    # Y ticks
    if y_tick_info:
        tick_positions, tick_labels, _ = zip(*y_tick_info)
        ax.set_yticks(list(tick_positions))
        ax.set_yticklabels(list(tick_labels), fontsize=7)

    ax.set_xlabel('Delta Effect (95% CI)', fontsize=9)
    ax.axhline(-0.5, color='#D9DEE3', linewidth=0.5)
    ax.axhline(current_y - 0.5, color='#D9DEE3', linewidth=0.5)
    ax.grid(True, axis='x', alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.5, current_y - 0.5)

    # Legend for harness markers
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([], [], marker=HARNESS_MARKERS[h], linestyle='None',
               markersize=8, color='#555555', label=h)
        for h in df['harness'].unique() if h in HARNESS_MARKERS
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=7,
              frameon=True, facecolor='white', edgecolor='#D9DEE3', title='Harness')
    ax.get_legend().get_title().set_fontsize(7)

    fig.suptitle('Harness Contrasts by Endpoint', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig.savefig(OUT_DIR / "figure_4b.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_4b.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_4b.pdf and figure_4b.png")


if __name__ == '__main__':
    main()
