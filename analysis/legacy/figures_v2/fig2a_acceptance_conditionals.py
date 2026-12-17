#!/usr/bin/env python3
"""
Figure 2a: Acceptance Conditionals
-----------------------------------
100% stacked bars per norm.
x-axis = norm (E, C, W), y-axis = proportion.
Colors: Improved=#2E7D6E, Unchanged=#C8CDD2, Worsened=#B5523B, Unknown=#E8D3C7.
Label bar ends with n.

Data: fig2a_acceptance_conditionals.csv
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
})

# Colors from spec §14.2
COLORS = {
    'improved': '#2E7D6E',
    'unchanged': '#C8CDD2',
    'worsened': '#B5523B',
    'unknown': '#E8D3C7',
}

NORM_LABELS = {
    'equality': 'Equality',
    'contribution': 'Contribution',
    'worstoff': 'Worst-off',
}

NORM_COLORS = {
    'equality': '#2A7F9E',
    'contribution': '#C9822B',
    'worstoff': '#7568A6',
}


def main():
    df = pd.read_csv(DATA_DIR / "fig2a_acceptance_conditionals.csv")

    # Check if norm_type has multiple values
    norm_types = df['norm_type'].unique()
    print(f"Figure 2a: norm types present: {list(norm_types)}")

    # Build a mapping of norm -> status -> proportion
    plot_data = {}
    for norm in norm_types:
        sub = df[df['norm_type'] == norm]
        status_order = ['improved', 'unchanged', 'worsened', 'unknown']
        proportions = {}
        ns = {}
        for s in status_order:
            match = sub[sub['norm_status'] == s]
            if len(match) > 0:
                proportions[s] = match['proportion'].values[0]
                ns[s] = match['n'].values[0]
            else:
                proportions[s] = 0.0
                ns[s] = 0
        total_n = sum(ns.values())
        plot_data[norm] = {'props': proportions, 'total_n': total_n}

    fig, ax = plt.subplots(figsize=(5, 4))

    x_pos = np.arange(len(norm_types))
    bar_width = 0.55
    categories = ['improved', 'unchanged', 'worsened', 'unknown']

    bottom = np.zeros(len(norm_types))
    bars = {}
    for cat in categories:
        vals = []
        for norm in norm_types:
            vals.append(plot_data[norm]['props'].get(cat, 0.0))
        bars[cat] = ax.bar(x_pos, vals, bar_width, bottom=bottom,
                           color=COLORS.get(cat, '#CCCCCC'),
                           edgecolor='white', linewidth=0.5,
                           label=cat.capitalize())
        bottom += vals

    # Label bar ends with n
    for i, norm in enumerate(norm_types):
        total_n = plot_data[norm]['total_n']
        ax.text(i, 1.02, f'n={total_n}', ha='center', va='bottom',
                fontsize=7, color='#333333')

    ax.set_xticks(x_pos)
    ax.set_xticklabels([NORM_LABELS.get(n, n.capitalize()) for n in norm_types], fontsize=9, fontweight='bold')
    ax.set_ylabel('Proportion', fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    # Legend
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
              ncol=len(categories), fontsize=7, frameon=False)

    fig.suptitle('Acceptance Conditionals by Norm', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])

    fig.savefig(OUT_DIR / "figure_2a.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_2a.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_2a.pdf and figure_2a.png")


if __name__ == '__main__':
    main()
