#!/usr/bin/env python3
"""
Figure 2c: Human Calibration
-----------------------------
Scatter plot comparing human judgments with simulator scores.
x = human_mean (1-10), y = sim_score_mean (1-10).
Each point = one allocation plan.
Diagonal reference line. Spearman rho in annotation.
Color by game (Learning vs Negotiation).

Data: fig2c_human_calibration.csv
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

GAME_COLORS = {
    'learning': '#5B9BD5',
    'negotiation': '#ED7D31',
}


def main():
    df = pd.read_csv(DATA_DIR / "fig2c_human_calibration.csv")

    # The data has one row per plan, but the plan_id column is a comma-separated list
    # However, the row represents an aggregate: n_plans, spearman_rho, human_mean, sim_score_mean
    # Some implementations may have one row per plan, so let's check if n_plans indicates aggregation

    # For the scatter, each point is one plan. The data may need to be expanded.
    # If n_plans > 1, we might need to expand, or just plot the aggregate
    print(f"Figure 2c: {len(df)} rows, games: {list(df['game'].unique())}")

    # Check if there are individual plan rows or just aggregated
    fig, ax = plt.subplots(figsize=(5, 5))

    # For each game, plot the points
    for game in ['negotiation', 'learning']:
        sub = df[df['game'] == game]
        if len(sub) == 0:
            continue

        x = sub['human_mean'].values
        y = sub['sim_score_mean'].values
        rho = sub['spearman_rho'].values[0] if len(sub) > 0 and 'spearman_rho' in sub.columns else None

        ax.scatter(x, y, c=GAME_COLORS[game], s=60, alpha=0.8,
                   edgecolors='white', linewidth=0.8, zorder=5,
                   label=f'{game.capitalize()} (rho={rho:.3f})' if rho is not None else game.capitalize())

    # Diagonal reference line
    lim_min = min(ax.get_xlim()[0], ax.get_ylim()[0])
    lim_max = max(ax.get_xlim()[1], ax.get_ylim()[1])
    # But base on data range
    all_human = df['human_mean'].values
    all_sim = df['sim_score_mean'].values
    data_min = min(all_human.min(), all_sim.min()) - 0.5
    data_max = max(all_human.max(), all_sim.max()) + 0.5
    ax.plot([data_min, data_max], [data_min, data_max], '--',
            color='#888888', linewidth=1.0, zorder=1, label='Perfect agreement')

    # Spearman annotation
    if 'spearman_rho' in df.columns and len(df) > 0:
        rho_val = df['spearman_rho'].values[0]
        p_val = df['p_value'].values[0]
        ax.text(0.95, 0.05, f'Spearman rho = {rho_val:.3f}\np = {p_val:.4f}',
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=8, color='#333333',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#D9DEE3', linewidth=0.5))

    ax.set_xlim(data_min, data_max)
    ax.set_ylim(data_min, data_max)
    ax.set_xlabel('Human Mean Rating (1-10)', fontsize=9)
    ax.set_ylabel('Simulator Score (1-10)', fontsize=9)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=True, facecolor='white', edgecolor='#D9DEE3', loc='upper left')
    ax.legend_.get_frame().set_linewidth(0.5)

    fig.suptitle('Human Calibration of Simulator Scores', fontsize=11, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig.savefig(OUT_DIR / "figure_2c.pdf", bbox_inches='tight')
    fig.savefig(OUT_DIR / "figure_2c.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figure_2c.pdf and figure_2c.png")


if __name__ == '__main__':
    main()
