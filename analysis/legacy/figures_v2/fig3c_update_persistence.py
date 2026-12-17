#!/usr/bin/env python3
"""
Figure 3c: Update Persistence
------------------------------
100% stacked bar showing the trajectory of normative updates.
Categories: strengthened, maintained, weakened, reverted, redirected.
Per system or overall. Colors for each category.

Data: fig3c_update_persistence.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import Counter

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

# Map trajectory patterns to categories
def classify_trajectory(traj_str):
    """
    Map a trajectory string like 'stable->stable', 'decrease->increase' etc.
    to a persistence category.

    Categories:
    - strengthened: stable->increase, increase->stable (norm strengthened)
    - maintained: stable->stable (no change, but already aligned)
    - weakened: stable->decrease, decrease->stable (norm weakened but recovers or starts weak)
    - reverted: increase->decrease, decrease->increase (oscillation)
    - redirected: increase->increase, decrease->decrease (consistent direction change)
    """
    mapping = {
        'stable->stable': 'maintained',
        'stable->increase': 'strengthened',
        'increase->stable': 'strengthened',
        'increase->increase': 'strengthened',
        'stable->decrease': 'weakened',
        'decrease->stable': 'weakened',
        'decrease->decrease': 'weakened',
        'increase->decrease': 'reverted',
        'decrease->increase': 'reverted',
    }
    return mapping.get(traj_str, traj_str)


CATEGORY_COLORS = {
    'strengthened': '#2E7D6E',
    'maintained': '#C8CDD2',
    'weakened': '#B5523B',
    'reverted': '#7568A6',
    'redirected': '#C9822B',
}

CATEGORY_ORDER = ['strengthened', 'maintained', 'weakened', 'reverted', 'redirected']


def main():
    df = pd.read_csv(DATA_DIR / "fig3c_update_persistence.csv")

    print(f"Figure 3c: {len(df)} rows")
    print(f"  trajectory_self: {Counter(df['trajectory_self'])}")
    print(f"  trajectory_generosity: {Counter(df['trajectory_generosity'])}")

    # Classify trajectories
    df['self_category'] = df['trajectory_self'].apply(classify_trajectory)
    df['generosity_category'] = df['trajectory_generosity'].apply(classify_trajectory)

    # Calculate proportions for each category
    def get_proportions(categories):
        counts = Counter(categories)
        total = sum(counts.values())
        props = {}
        for cat in CATEGORY_ORDER:
            props[cat] = counts.get(cat, 0) / total if total > 0 else 0
        return props, counts, total

    self_props, self_counts, self_total = get_proportions(df['self_category'])
    gen_props, gen_counts, gen_total = get_proportions(df['generosity_category'])

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharey=True)

    for idx, (props, counts, total, title) in enumerate([
        (self_props, self_counts, self_total, 'Self Norm'),
        (gen_props, gen_counts, gen_total, 'Generosity Norm'),
    ]):
        ax = axes[idx]

        bottom = 0
        for cat in CATEGORY_ORDER:
            val = props.get(cat, 0)
            if val > 0:
                ax.bar(0, val, bottom=bottom, width=0.5,
                       color=CATEGORY_COLORS.get(cat, '#CCCCCC'),
                       edgecolor='white', linewidth=0.5, label=cat.capitalize())
                # Add text label in the middle of the segment
                if val > 0.05:
                    ax.text(0, bottom + val / 2, f'{val:.0%}',
                            ha='center', va='center', fontsize=8, fontweight='bold',
                            color='white' if cat in ['strengthened', 'weakened', 'reverted'] else '#555555')
                bottom += val

        ax.set_title(f'{title}\n(n={total})', fontsize=9, fontweight='bold')
        ax.set_xticks([])
        ax.set_ylabel('Proportion' if idx == 0 else '', fontsize=9)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax.grid(True, axis='y', alpha=0.4)
        ax.set_axisbelow(True)

    # Shared legend below
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[cat])
               for cat in CATEGORY_ORDER]
    fig.legend(handles, [c.capitalize() for c in CATEGORY_ORDER],
               loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=5, fontsize=7, frameon=False)

    fig.suptitle('Persistence of Normative Updates', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.92])

    fig.savefig(OUT_DIR / "figure_3c.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_3c.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_3c.pdf and figure_3c.png")


if __name__ == '__main__':
    main()
