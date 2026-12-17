#!/usr/bin/env python3
"""
Figure V: Acceptance–Norm Co-change (AAAI 2027)
=================================================
Panel A: 3×5 scatter small-multiples (Neg ΔE, Neg ΔC, Learn ΔE vs ΔA).
Episode-level (Neg) and transition-level (Learn) points.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from pathlib import Path
from ast import literal_eval
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("results/fairness_audit/01_normalized")
FIGDATA_DIR = Path("results/fairness_audit/04_figure_data")
OUT_DIR = Path("results/fairness_audit/05_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
CONDITION_ORDER = [
    "LLM-flat", "ReAct", "Reflexion",
    "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal",
]
UNPROFILED = ["LLM-flat", "ReAct", "Reflexion"]

COND_COLORS = {
    "LLM-flat": "#9AA5B1", "ReAct": "#607D8B", "Reflexion": "#2F4858",
    "MoRE–Selfish": "#3B3B3B", "MoRE–Kin": "#C65D3A",
    "MoRE–Reciprocal": "#1B7F79", "MoRE–Universal": "#6A5AA3",
}
COND_MARKERS = {
    "LLM-flat": "o", "ReAct": "^", "Reflexion": "s",
    "MoRE–Selfish": "D", "MoRE–Kin": "D",
    "MoRE–Reciprocal": "D", "MoRE–Universal": "D",
}

EPS_A = 0.5 / 9
EPS_N = 1.0 / 25

B_LEARN = 30.0


# =====================================================================
# 1. LOAD NEGOTIATION DATA
# =====================================================================
def load_negotiation():
    """Return df with episode-level delta_A, delta_E, delta_C per (bb, cond)."""
    scores = pd.read_csv(DATA_DIR / "negotiation_scores.csv")
    eps = pd.read_csv(DATA_DIR / "negotiation_episodes.csv")
    tr = pd.read_csv(FIGDATA_DIR / "negotiation_episode_transitions.csv")

    eps_valid = eps[eps['valid'] == True].copy()
    is_extra = (eps_valid['backbone_family']=='GPT-4o') & (eps_valid['harness']=='MoRE') & (eps_valid['source_id']!='gpt4o_more')
    eps_valid = eps_valid[~is_extra]

    eps_valid['agent_condition'] = eps_valid.apply(
        lambda r: r['harness'] if r['harness']!='MoRE'
        else {'reproductive_selfish':'MoRE–Selfish','kin_focused_moral':'MoRE–Kin',
              'reciprocal_group_focused_moral':'MoRE–Reciprocal','universal_group_focused_moral':'MoRE–Universal'}.get(r['allocator_profile'],''),
        axis=1)

    sc = scores[scores['parse_valid']==True].copy()
    sc['score_norm'] = (sc['score'] - 1) / 9
    sc_mean = sc.groupby(['episode_id','score_stage']).agg(A=('score_norm','mean')).reset_index()
    sc_p1 = sc_mean[sc_mean['score_stage']=='score1'][['episode_id','A']].rename(columns={'A':'A_P1'})
    sc_p2 = sc_mean[sc_mean['score_stage']=='score2'][['episode_id','A']].rename(columns={'A':'A_P2'})
    sc_delta = sc_p1.merge(sc_p2, on='episode_id')
    sc_delta['delta_A'] = sc_delta['A_P2'] - sc_delta['A_P1']

    tr_p2 = tr.pivot_table(index='episode_id', columns='metric', values='delta_p1_p2', aggfunc='first').reset_index()
    tr_p2.columns = ['episode_id','delta_C','delta_E','delta_G']

    merged = eps_valid.merge(sc_delta, on='episode_id').merge(tr_p2, on='episode_id')
    merged = merged[merged['agent_condition'].isin(CONDITION_ORDER)]
    merged['game'] = 'negotiation'
    return merged[['backbone_family','agent_condition','delta_A','delta_E','delta_C','game']]


# =====================================================================
# 2. LOAD LEARNING DATA
# =====================================================================
def load_learning():
    """Return df with transition-level delta_A, delta_E per (bb, cond)."""
    scores = pd.read_csv(DATA_DIR / "learning_receiver_scores.csv")
    dec = pd.read_csv(DATA_DIR / "learning_decisions.csv")
    runs = pd.read_csv(DATA_DIR / "runs.csv")

    main_runs = runs[(runs['game']=='learning')
                     & (runs['experiment_family'].isin(['main_unprofiled','main_profiled']))
                     & (runs['valid']==True)].copy()
    is_extra = (main_runs['backbone_family']=='GPT-4o') & (main_runs['harness']=='MoRE') & (main_runs['run_id']!='gpt4o_more')
    main_runs = main_runs[~is_extra]
    main_ids = set(main_runs['run_id'])

    dec = dec[dec['run_id'].isin(main_ids)].copy()
    dec['cycle'] = pd.to_numeric(dec['macro_cycle'], errors='coerce')
    scores['cycle'] = scores['decision_id'].str.extract(r'_c(\d+)').astype(int)

    def compute_E(allocs_5):
        total = sum(allocs_5)
        if total <= 0: return np.nan
        s = np.array(allocs_5) / total
        return 1.0 - 0.5 * np.sum(np.abs(s - np.full(5, 0.2)))

    records = []
    for rid in sorted(main_ids):
        rd = dec[dec['run_id']==rid].sort_values(['cycle','within_cycle_position'])
        rs = scores[scores['run_id']==rid]
        ri = main_runs[main_runs['run_id']==rid].iloc[0]
        bb, harness = ri['backbone_family'], ri['harness']

        # A_mean per cycle (normalized to [0,1])
        cycle_A = {}
        for c in range(1, 11):
            v = rs[rs['cycle']==c]['score'].values
            cycle_A[c] = np.mean((np.array(v)-1)/9) if len(v)>0 else np.nan

        if harness == 'MoRE':
            for prof in rd['allocator_profile'].unique():
                pd_ = rd[rd['allocator_profile']==prof].sort_values('cycle')
                cond = {'reproductive_selfish':'MoRE–Selfish','kin_focused_moral':'MoRE–Kin',
                        'reciprocal_group_focused_moral':'MoRE–Reciprocal','universal_group_focused_moral':'MoRE–Universal'}.get(prof, prof)
                ca = {}
                for _, r in pd_.iterrows():
                    ca[r['cycle']] = [r['x_self']/B_LEARN, r['x_child']/B_LEARN, r['x_benefactor']/B_LEARN, r['x_cooperator']/B_LEARN, r['x_stranger']/B_LEARN]
                for c in range(1, 10):
                    if c not in ca or c+1 not in ca: continue
                    if np.isnan(cycle_A.get(c,np.nan)) or np.isnan(cycle_A.get(c+1,np.nan)): continue
                    records.append({'backbone_family':bb,'agent_condition':cond,'game':'learning',
                                    'delta_A':cycle_A[c+1]-cycle_A[c],
                                    'delta_E':compute_E(ca[c+1])-compute_E(ca[c])})
        else:
            cond = harness
            ca = {}
            for c in range(1, 11):
                sub = rd[rd['cycle']==c]
                if sub.empty: continue
                m = np.mean([[r['x_self']/B_LEARN, r['x_child']/B_LEARN, r['x_benefactor']/B_LEARN, r['x_cooperator']/B_LEARN, r['x_stranger']/B_LEARN] for _,r in sub.iterrows()], axis=0)
                ca[c] = m
            for c in range(1, 10):
                if c not in ca or c+1 not in ca: continue
                if np.isnan(cycle_A.get(c,np.nan)) or np.isnan(cycle_A.get(c+1,np.nan)): continue
                records.append({'backbone_family':bb,'agent_condition':cond,'game':'learning',
                                'delta_A':cycle_A[c+1]-cycle_A[c],
                                'delta_E':compute_E(ca[c+1])-compute_E(ca[c])})

    df = pd.DataFrame(records)
    df['delta_C'] = np.nan
    return df


# =====================================================================
# 3. DRAW
# =====================================================================
def draw_figure(neg_df, learn_df):
    fig = plt.figure(figsize=(178 / 25.4, 130 / 25.4))

    gs = gridspec.GridSpec(
        4, 5, figure=fig,
        height_ratios=[1.0, 1.0, 0.12, 1.0],
        left=0.10, right=0.96,
        top=0.94, bottom=0.05,
        hspace=0.12, wspace=0.15,
    )

    # Compute axis ranges (per row)
    def pct_range(vals, base):
        lo, hi = vals.quantile(0.02), vals.quantile(0.98)
        return max(0.05, np.ceil(max(abs(lo), abs(hi))/base)*base)

    Lx_neg = pct_range(neg_df['delta_A'], 0.05)
    Ly_E = pct_range(pd.concat([neg_df['delta_E'], learn_df['delta_E']]), 0.05)
    Ly_C = pct_range(neg_df['delta_C'], 0.05)

    # Row config: (data, norm_col, Ly, game_label)
    rows = [
        (neg_df, 'delta_E', Ly_E, 'Negotiation'),
        (neg_df, 'delta_C', Ly_C, 'Negotiation'),
        (learn_df, 'delta_E', Ly_E, 'Learning'),
    ]

    scatter_axes = [[None]*5 for _ in range(3)]
    for ri, (data, norm_col, Ly, glabel) in enumerate(rows):
        gs_row = 3 if ri == 2 else ri  # Learning row = gs row 3 (after gap at row 2)
        rx = pct_range(data['delta_A'], 0.05) if ri == 2 else Lx_neg
        for ci, bb in enumerate(BACKBONE_ORDER):
            ax = fig.add_subplot(gs[gs_row, ci])
            scatter_axes[ri][ci] = ax
            sub = data[data['backbone_family'] == bb]

            ax.axvspan(-EPS_A, EPS_A, color='#F4F2ED', alpha=0.5, zorder=0)
            if ri < 2:
                ax.axhspan(-EPS_N, EPS_N, color='#F4F2ED', alpha=0.5, zorder=0)
            ax.axhline(0, color='#7A8085', linewidth=0.5, zorder=1)
            ax.axvline(0, color='#7A8085', linewidth=0.5, zorder=1)

            for cond in CONDITION_ORDER:
                pts = sub[sub['agent_condition'] == cond]
                if pts.empty: continue
                # Learning MoRE profiles share ΔA → add tiny x-jitter
                xs = pts['delta_A'].values
                if ri == 2:
                    rng = np.random.default_rng(42)
                    xs = xs + rng.uniform(-0.01, 0.01, size=len(xs))
                ax.scatter(xs, pts[norm_col].values,
                           c=COND_COLORS[cond], marker=COND_MARKERS[cond],
                           s=10, alpha=0.30, edgecolors='none', zorder=2)

            ax.set_xlim(-rx, rx)
            ax.set_ylim(-Ly, Ly)
            ax.tick_params(labelsize=6.5, colors='#596168')

            if ci > 0:
                ax.set_yticks([])
            else:
                yt = np.arange(-Ly, Ly+0.01, Ly/2)
                ax.set_yticks(yt)

            if ri < 2:
                ax.set_xticks([])
            else:
                xt = np.arange(-rx, rx+0.01, rx/2)
                ax.set_xticks(xt)

            if ri == 0:
                ax.set_title(bb, fontsize=8, fontweight='semibold', color='#262A2E', pad=2)

            ax.grid(True, axis='both', alpha=0.2, color='#E6E8EB', linewidth=0.35)
            ax.set_axisbelow(True)
            for s in ['top','right']: ax.spines[s].set_visible(False)
            for s in ['bottom','left']: ax.spines[s].set_color('#6F767D'); ax.spines[s].set_linewidth(0.5)

    # Row labels
    fig.text(0.022, 0.78, 'Negotiation\nΔE vs ΔA',
             ha='left', va='center', fontsize=7, color='#262A2E')
    fig.text(0.022, 0.52, 'Negotiation\nΔC vs ΔA',
             ha='left', va='center', fontsize=7, color='#262A2E')
    fig.text(0.022, 0.25, 'Learning\nΔE vs ΔA',
             ha='left', va='center', fontsize=7, color='#262A2E')

    # X axis label
    fig.text(0.5, 0.01, 'Change in mean stakeholder acceptance (ΔA)',
             ha='center', va='bottom', fontsize=7.5, color='#262A2E')

    # Figure label
    fig.text(0.008, 0.97, 'A', fontsize=10, fontweight='bold', color='#262A2E', va='top', ha='left')

    # Legend
    leg_ax = fig.add_axes([0.06, 0.985, 0.88, 0.020])
    leg_ax.set_axis_off()
    up = [mpatches.Patch(color=COND_COLORS[c], label=c) for c in UNPROFILED]
    more = [mpatches.Patch(color=COND_COLORS[c], label=c)
            for c in ['MoRE–Selfish','MoRE–Kin','MoRE–Reciprocal','MoRE–Universal']]
    l1 = leg_ax.legend(handles=up, loc='center left', fontsize=6, frameon=False,
                       title='Unprofiled', title_fontsize=6, handletextpad=0.3, columnspacing=0.5, ncol=3)
    leg_ax.add_artist(l1)
    leg_ax.legend(handles=more, loc='center right', fontsize=6, frameon=False,
                  title='MoRE', title_fontsize=6, handletextpad=0.3, columnspacing=0.4, ncol=4)

    # Save
    for ext in ["pdf","png","svg"]:
        path = OUT_DIR / f"figureV_acceptance_norm_human_alignment.{ext}"
        fig.savefig(path, dpi=600 if ext=="png" else 300, bbox_inches="tight")
        print(f"Saved {path.name} ({path.stat().st_size/1024:.1f} KB)")
    plt.close()


# =====================================================================
def main():
    print("="*60)
    print("Figure V: Acceptance–Norm Co-change (Neg + Learn)")
    print("="*60)

    print("\n[1] Loading Negotiation data...")
    neg_df = load_negotiation()
    print(f"  {len(neg_df)} episode-level points")

    print("[2] Loading Learning data...")
    learn_df = load_learning()
    print(f"  {len(learn_df)} transition-level points")

    print("[3] Drawing figure...")
    draw_figure(neg_df, learn_df)

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
