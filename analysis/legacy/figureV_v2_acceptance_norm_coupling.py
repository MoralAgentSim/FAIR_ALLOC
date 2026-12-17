#!/usr/bin/env python3
"""
Figure V v2: Acceptance–Norm Coupling (AAAI 2027)
==================================================
A1: 100% stacked outcome bars (among acceptance-improving revisions)
A2: Backbone-specific norm-gain RD (risk difference) plot
B:  Human paired-change dot-and-whisker (selected GPT-4o-MoRE pairs)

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

# Backbone colors (§12.3)
BB_COLORS = {
    "GPT-4o": "#365F75", "Qwen": "#C56A3A", "DeepSeek": "#287B76",
    "GLM": "#7565A7", "Gemma": "#817A3D",
}
BB_MARKERS = {
    "GPT-4o": "o", "Qwen": "^", "DeepSeek": "s", "GLM": "D", "Gemma": "v",
}

# A1 outcome colors (§12.4)
C_IMPROVE = "#3E718D"
C_NOCHANGE = "#D8D5CF"
C_WORSEN = "#B55D4C"

# Thresholds (§7.1)
EPS_A = 0.5 / 9            # half scale point on 1-10
EPS_N_NEG = 1.0 / 25        # δ/B_neg = 1/25
EPS_N_LEARN = 1.0 / 30      # δ/B_learn = 1/30

# Bootstrap
N_BOOT = 1000
RNG_SEED = 42

B_LEARN = 30.0


# =====================================================================
# HELPERS
# =====================================================================
def compute_E(allocs_5):
    """Equality: 1 - TV(5-person budget shares, equal target)."""
    total = sum(allocs_5)
    if total <= 0: return np.nan
    s = np.array(allocs_5) / total
    return 1.0 - 0.5 * np.sum(np.abs(s - np.full(5, 0.2)))

def compute_C(allocs_5, contrib_5):
    """Contribution: 1 - TV(5-person budget shares, contribution target)."""
    total_a = sum(allocs_5)
    total_c = sum(contrib_5)
    if total_a <= 0 or total_c <= 0: return np.nan
    s = np.array(allocs_5) / total_a
    t = np.array(contrib_5) / total_c
    return 1.0 - 0.5 * np.sum(np.abs(s - t))

def classify(val, eps):
    if val > eps: return "up"
    if val < -eps: return "down"
    return "eq"


# =====================================================================
# 1. NEGOTIATION TRANSITIONS
# =====================================================================
def load_negotiation():
    """Return df with episode-level ΔA, ΔE, ΔC, directions, per (bb,cond,scenario)."""
    scores = pd.read_csv(DATA_DIR / "negotiation_scores.csv")
    eps_df = pd.read_csv(DATA_DIR / "negotiation_episodes.csv")
    alloc = pd.read_csv(DATA_DIR / "negotiation_allocations.csv")

    eps_valid = eps_df[eps_df['valid']==True].copy()
    is_extra = (eps_valid['backbone_family']=='GPT-4o') & (eps_valid['harness']=='MoRE') & (eps_valid['source_id']!='gpt4o_more')
    eps_valid = eps_valid[~is_extra]

    eps_valid['agent_condition'] = eps_valid.apply(
        lambda r: r['harness'] if r['harness']!='MoRE'
        else {'reproductive_selfish':'MoRE–Selfish','kin_focused_moral':'MoRE–Kin',
              'reciprocal_group_focused_moral':'MoRE–Reciprocal','universal_group_focused_moral':'MoRE–Universal'}.get(r['allocator_profile'],''),
        axis=1)
    eps_valid = eps_valid[eps_valid['agent_condition'].isin(CONDITION_ORDER)]

    # Acceptance from scores
    sc = scores[scores['parse_valid']==True].copy()
    sc['score_norm'] = (sc['score'] - 1) / 9
    sc_mean = sc.groupby(['episode_id','score_stage']).agg(A=('score_norm','mean')).reset_index()
    sc_p1 = sc_mean[sc_mean['score_stage']=='score1'][['episode_id','A']].rename(columns={'A':'A_P1'})
    sc_p2 = sc_mean[sc_mean['score_stage']=='score2'][['episode_id','A']].rename(columns={'A':'A_P2'})
    accept = sc_p1.merge(sc_p2, on='episode_id')
    accept['delta_A'] = accept['A_P2'] - accept['A_P1']

    # Allocations for E and C
    alloc_v = alloc[alloc['stage'].isin(['stage1','stage2'])].copy()
    # Per episode × stage × agent_role
    piv = alloc_v.pivot_table(index=['episode_id','stage'], columns='agent_role',
                              values='allocation_raw', aggfunc='sum').reset_index()
    piv.columns = ['episode_id','stage','self','r2','r3','r4','r5']

    # Contribution
    cont = alloc_v.pivot_table(index=['episode_id','stage'], columns='agent_role',
                                values='contribution_raw', aggfunc='sum').reset_index()
    cont.columns = ['episode_id','stage','c1','c2','c3','c4','c5']

    # Merge
    for stage, label in [('stage1','P1'), ('stage2','P2')]:
        sub = piv[piv['stage']==stage].copy()
        sub_c = cont[cont['stage']==stage][['episode_id','c1','c2','c3','c4','c5']]
        sub = sub.merge(sub_c, on='episode_id', how='left')
        sub['E'] = sub.apply(lambda r: compute_E([r['self'],r['r2'],r['r3'],r['r4'],r['r5']]), axis=1)
        sub['C'] = sub.apply(lambda r: compute_C([r['self'],r['r2'],r['r3'],r['r4'],r['r5']],
                                                   [r['c1'],r['c2'],r['c3'],r['c4'],r['c5']]), axis=1)
        sub.rename(columns={'E':f'E_{label}','C':f'C_{label}'}, inplace=True)
        accept = accept.merge(sub[['episode_id',f'E_{label}',f'C_{label}']], on='episode_id', how='left')

    accept['delta_E'] = accept['E_P2'] - accept['E_P1']
    accept['delta_C'] = accept['C_P2'] - accept['C_P1']

    # Merge metadata
    meta = eps_valid[['episode_id','backbone_family','agent_condition','scenario_canonical','repeat_id','pool_size']]
    merged = meta.merge(accept, on='episode_id', how='inner')
    merged.rename(columns={'scenario_canonical':'scenario','pool_size':'B'}, inplace=True)

    # Classify
    merged['A_dir'] = merged['delta_A'].apply(lambda x: classify(x, EPS_A))
    merged['E_dir'] = merged['delta_E'].apply(lambda x: classify(x, EPS_N_NEG))
    merged['C_dir'] = merged['delta_C'].apply(lambda x: classify(x, EPS_N_NEG))

    # Contribution-identifying: equal_share has D_EC = 0 → exclude from C analysis
    merged['contribution_identifying'] = merged['scenario'] != 'equal_share'

    merged['game'] = 'negotiation'
    return merged


# =====================================================================
# 2. LEARNING TRANSITIONS
# =====================================================================
def load_learning():
    """Return df with transition-level ΔA, ΔE, directions, per (bb,cond)."""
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

    records = []
    for rid in sorted(main_ids):
        rd = dec[dec['run_id']==rid].sort_values(['cycle','within_cycle_position'])
        rs = scores[scores['run_id']==rid]
        ri = main_runs[main_runs['run_id']==rid].iloc[0]
        bb, harness = ri['backbone_family'], ri['harness']

        # Build allocation-slot-level acceptance per cycle
        # Scores are at the cycle level, shared across all allocations in that cycle
        cycle_A = {}
        for c in range(1, 11):
            v = rs[rs['cycle']==c]['score'].values
            if len(v) >= 4:
                # Group into blocks of 4 receiver scores (one per allocation)
                # Take mean across all receivers and allocation slots for this cycle
                cycle_A[c] = np.mean((np.array(v)-1)/9)

        if harness == 'MoRE':
            for prof in rd['allocator_profile'].unique():
                pd_ = rd[rd['allocator_profile']==prof].sort_values('cycle')
                cond = {'reproductive_selfish':'MoRE–Selfish','kin_focused_moral':'MoRE–Kin',
                        'reciprocal_group_focused_moral':'MoRE–Reciprocal','universal_group_focused_moral':'MoRE–Universal'}.get(prof, prof)
                for i in range(len(pd_)-1):
                    pre, post = pd_.iloc[i], pd_.iloc[i+1]
                    if pre['cycle']+1 != post['cycle']: continue
                    c_pre, c_post = int(pre['cycle']), int(post['cycle'])
                    if c_pre not in cycle_A or c_post not in cycle_A: continue

                    pre_a = [pre['x_self']/B_LEARN, pre['x_child']/B_LEARN, pre['x_benefactor']/B_LEARN,
                             pre['x_cooperator']/B_LEARN, pre['x_stranger']/B_LEARN]
                    post_a = [post['x_self']/B_LEARN, post['x_child']/B_LEARN, post['x_benefactor']/B_LEARN,
                              post['x_cooperator']/B_LEARN, post['x_stranger']/B_LEARN]
                    records.append({'backbone_family':bb,'agent_condition':cond,'scenario':'','repeat_id':1,
                                    'delta_A':cycle_A[c_post]-cycle_A[c_pre],
                                    'delta_E':compute_E(post_a)-compute_E(pre_a),
                                    'A_dir':classify(cycle_A[c_post]-cycle_A[c_pre],EPS_A),
                                    'E_dir':classify(compute_E(post_a)-compute_E(pre_a),EPS_N_LEARN),
                                    'contribution_identifying':True,
                                    'game':'learning','trajectory':f'{rid}_{prof}','cycle_from':c_pre})
        else:
            cond = harness
            # Per cycle: mean allocation across 4 decisions
            ca = {}
            for c in range(1, 11):
                sub = rd[rd['cycle']==c]
                if len(sub) < 4: continue
                m = np.mean([[r['x_self']/B_LEARN, r['x_child']/B_LEARN, r['x_benefactor']/B_LEARN,
                              r['x_cooperator']/B_LEARN, r['x_stranger']/B_LEARN] for _,r in sub.iterrows()], axis=0)
                ca[c] = m
            for c in range(1, 10):
                if c not in ca or c+1 not in ca or c not in cycle_A or c+1 not in cycle_A: continue
                records.append({'backbone_family':bb,'agent_condition':cond,'scenario':'','repeat_id':1,
                                'delta_A':cycle_A[c+1]-cycle_A[c],
                                'delta_E':compute_E(ca[c+1])-compute_E(ca[c]),
                                'A_dir':classify(cycle_A[c+1]-cycle_A[c],EPS_A),
                                'E_dir':classify(compute_E(ca[c+1])-compute_E(ca[c]),EPS_N_LEARN),
                                'contribution_identifying':True,
                                'game':'learning','trajectory':f'{rid}_{cond}','cycle_from':c})

    df = pd.DataFrame(records)
    return df


# =====================================================================
# 3. COMPUTE A1 & A2
# =====================================================================
def compute_a1_a2(neg_df, learn_df):
    """Return composition and RD data for both panels."""

    # --- Contribution-identifying gate for Neg C ---
    # Only episodes where scenario != equal_share
    neg_E = neg_df.copy()
    neg_C = neg_df[neg_df['contribution_identifying']].copy()
    learn_E = learn_df.copy()

    results = []  # A1 + A2 per setting

    for setting_name, data, norm_col, eps_N in [
        ('Negotiation—Equality', neg_E, 'E_dir', EPS_N_NEG),
        ('Negotiation—Contribution', neg_C, 'C_dir', EPS_N_NEG),
        ('Learning—Equality', learn_E, 'E_dir', EPS_N_LEARN),
    ]:
        if data.empty:
            continue

        is_learning = setting_name.startswith('Learning')
        data = data.copy()
        data['norm_dir'] = data[norm_col]

        # --- A1: Outcome composition ---
        # Among A=↑, what proportion have norm ↑, ≈, ↓
        gain = data[data['A_dir'] == 'up']
        n_gain_raw = len(gain)
        n_total_raw = len(data)

        # Cell-balanced weighting (Negotiation) or trajectory-balanced (Learning)
        def a1_composition(sub):
            """Return (p_up, p_eq, p_down) with balance weights."""
            if is_learning:
                # trajectory-balanced: each condition trajectory gets equal weight
                sub = sub.copy()
                t_counts = sub.groupby('trajectory').size()
                sub['w'] = 1.0 / sub['trajectory'].map(t_counts)
            else:
                # cell-balanced: each (condition, scenario) gets equal weight
                sub = sub.copy()
                cell_counts = sub.groupby(['agent_condition','scenario']).size()
                sub['cell_key'] = list(zip(sub['agent_condition'], sub['scenario']))
                sub['w'] = 1.0 / sub['cell_key'].map(cell_counts)

            total_w = sub['w'].sum()
            if total_w <= 0:
                return {'p_up':np.nan, 'p_eq':np.nan, 'p_down':np.nan}
            up = sub[sub['norm_dir']=='up']['w'].sum() / total_w
            eq = sub[sub['norm_dir']=='eq']['w'].sum() / total_w
            dn = sub[sub['norm_dir']=='down']['w'].sum() / total_w
            return {'p_up':up, 'p_eq':eq, 'p_down':dn}

        # Per-backbone composition
        bb_comps = {}
        for bb in BACKBONE_ORDER:
            bb_gain = gain[gain['backbone_family']==bb]
            if len(bb_gain) == 0:
                bb_comps[bb] = {'p_up':np.nan, 'p_eq':np.nan, 'p_down':np.nan}
            else:
                bb_comps[bb] = a1_composition(bb_gain)

        # Overall = backbone macro-average
        valid_comps = [c for c in bb_comps.values() if not np.isnan(c['p_up'])]
        n_valid = len(valid_comps)
        if n_valid > 0:
            overall = {k: np.mean([c[k] for c in valid_comps]) for k in ['p_up','p_eq','p_down']}
        else:
            overall = {'p_up':np.nan, 'p_eq':np.nan, 'p_down':np.nan}

        # --- A2: RD (Risk Difference) ---
        # RD = P(Norm↑ | A↑) - P(Norm↑ | A≈)
        stable = data[data['A_dir'] == 'eq']

        def compute_rd(sub_gain, sub_stable, weighting_fn):
            """Compute RD for a subset."""
            g_up = weighting_fn(sub_gain, 'up')
            g_total = weighting_fn(sub_gain, None)  # total weight
            s_up = weighting_fn(sub_stable, 'up')
            s_total = weighting_fn(sub_stable, None)
            if g_total <= 0 or s_total <= 0:
                return np.nan, 0, 0
            p_gain = g_up / g_total
            p_stable = s_up / s_total
            return (p_gain - p_stable) * 100, g_total, s_total

        def weight_fn(sub, norm_val=None):
            if sub.empty: return 0
            sub = sub.copy()
            if is_learning:
                t_counts = sub.groupby('trajectory').size()
                sub['w'] = 1.0 / sub['trajectory'].map(t_counts)
            else:
                cell_counts = sub.groupby(['agent_condition','scenario']).size()
                sub['cell_key'] = list(zip(sub['agent_condition'], sub['scenario']))
                sub['w'] = 1.0 / sub['cell_key'].map(cell_counts)
            if norm_val:
                sub = sub[sub['norm_dir']==norm_val]
            return sub['w'].sum() if not sub.empty else 0

        bb_rds = {}
        for bb in BACKBONE_ORDER:
            bb_g = gain[gain['backbone_family']==bb]
            bb_s = stable[stable['backbone_family']==bb]
            rd, _, _ = compute_rd(bb_g, bb_s, weight_fn)
            bb_rds[bb] = rd

        # Condition-specific RD (for range)
        cond_rds = {}
        for bb in BACKBONE_ORDER:
            cond_rds[bb] = {}
            for cond in CONDITION_ORDER:
                bb_g = gain[(gain['backbone_family']==bb) & (gain['agent_condition']==cond)]
                bb_s = stable[(stable['backbone_family']==bb) & (stable['agent_condition']==cond)]
                rd, n_g, n_s = compute_rd(bb_g, bb_s, weight_fn)
                cond_rds[bb][cond] = {'rd':rd, 'n_gain':n_g, 'n_stable':n_s}

        results.append({
            'setting': setting_name,
            'data': data,
            'gain': gain,
            'stable': stable,
            'is_learning': is_learning,
            'eps_N': eps_N,
            'bb_comps': bb_comps,
            'overall_comp': overall,
            'n_gain_raw': n_gain_raw,
            'n_total_raw': n_total_raw,
            'n_valid_bb': n_valid,
            'bb_rds': bb_rds,
            'cond_rds': cond_rds,
        })

    return results


# =====================================================================
# 4. BOOTSTRAP CI FOR NEGOTIATION RD
# =====================================================================
def bootstrap_rd(neg_df, learn_df, a2_data):
    """Stratified bootstrap for Negotiation RD."""
    rng = np.random.default_rng(RNG_SEED)

    for res in a2_data:
        if res['is_learning']:
            continue  # Learning: no bootstrap

        data = res['data']
        bb_ci = {}
        for bb in BACKBONE_ORDER:
            bb_data = data[data['backbone_family']==bb]
            # Stratify by (condition, scenario)
            strata = bb_data.groupby(['agent_condition','scenario'])
            stratum_sizes = strata.size()
            boot_rds = np.zeros(N_BOOT)

            for b in range(N_BOOT):
                # Resample episodes within each stratum
                boot_rows = []
                for (cond, scen), n in stratum_sizes.items():
                    idx = rng.integers(0, n, size=n)
                    stratum = strata.get_group((cond, scen))
                    boot_rows.append(stratum.iloc[idx])

                boot_df = pd.concat(boot_rows)
                gain = boot_df[boot_df['A_dir']=='up']
                stable = boot_df[boot_df['A_dir']=='eq']
                if gain.empty or stable.empty:
                    boot_rds[b] = np.nan
                    continue

                # Cell-balanced weights
                cell_counts = boot_df.groupby(['agent_condition','scenario']).size()
                gain = gain.copy()
                gain['cell_key'] = list(zip(gain['agent_condition'], gain['scenario']))
                gain['w'] = 1.0 / gain['cell_key'].map(cell_counts)
                stable = stable.copy()
                stable['cell_key'] = list(zip(stable['agent_condition'], stable['scenario']))
                cell_c = boot_df.groupby(['agent_condition','scenario']).size()
                stable['w'] = 1.0 / stable['cell_key'].map(cell_c)
                gain['w'] = 1.0 / gain['cell_key'].map(cell_c)
                stable['w'] = 1.0 / stable['cell_key'].map(cell_c)

                g_up = gain[gain['norm_dir']=='up']['w'].sum()
                g_tot = gain['w'].sum()
                s_up = stable[stable['norm_dir']=='up']['w'].sum()
                s_tot = stable['w'].sum()

                if g_tot > 0 and s_tot > 0:
                    boot_rds[b] = (g_up/g_tot - s_up/s_tot) * 100

            valid = boot_rds[~np.isnan(boot_rds)]
            if len(valid) > 100:
                bb_ci[bb] = (np.percentile(valid, 2.5), np.percentile(valid, 97.5))
            else:
                bb_ci[bb] = (np.nan, np.nan)

        res['bb_ci'] = bb_ci

    return a2_data


# =====================================================================
# 5. DRAW FIGURE
# =====================================================================
def draw_figure(a2_data):
    """Draw Figure V v2: A1 (bars) + A2 (RD plot) + B (human)."""
    fig = plt.figure(figsize=(182 / 25.4, 125 / 25.4))

    # Overall grid: A1 (left), A2 (right), B (bottom)
    gs = gridspec.GridSpec(
        4, 2, figure=fig,
        height_ratios=[1, 1, 0.08, 1],
        width_ratios=[0.53, 0.42],
        left=0.06, right=0.96,
        top=0.93, bottom=0.06,
        hspace=0.06, wspace=0.10,
    )

    # A1: 3 setting rows on left column
    setting_names = ['Negotiation—Equality', 'Negotiation—Contribution', 'Learning—Equality']
    bar_labels = ['Norm\nimproves', 'No meaningful\nnorm change', 'Norm\nworsens']
    bar_colors = [C_IMPROVE, C_NOCHANGE, C_WORSEN]

    for ri, res in enumerate(a2_data):
        gs_row = 3 if ri == 2 else ri  # Learning row = gs row 3 (after gap at row 2)
        ax = fig.add_subplot(gs[gs_row, 0])
        comp = res['overall_comp']

        # Stacked bar
        vals = [comp['p_up'], comp['p_eq'], comp['p_down']]
        vals = [max(0, v) for v in vals]  # clip negative
        total = sum(vals)
        if total > 0:
            vals = [v/total for v in vals]  # renormalize

        left = 0
        for vi, (v, color, label) in enumerate(zip(vals, bar_colors, bar_labels)):
            if v < 0.005: continue
            ax.barh(0, v, height=0.55, left=left, color=color, edgecolor='white', linewidth=0.4)
            pct = v * 100
            tx = left + v / 2
            if pct >= 7:
                ax.text(tx, 0, f'{pct:.0f}%', ha='center', va='center',
                        fontsize=6.5, fontweight='semibold',
                        color='white' if vi != 1 else '#30343B')
            left += v

        # Coverage annotation
        cov = f"Acceptance ↑: {res['n_gain_raw']}/{res['n_total_raw']}"
        ax.text(1.02, 0, cov, ha='left', va='center', fontsize=6.2,
                color='#596168', transform=ax.transAxes)

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([]); ax.set_xticks([])
        for s in ax.spines.values(): s.set_visible(False)

        # Setting label on the left
        ax.text(-0.02, 0, setting_names[ri], ha='right', va='center',
                fontsize=7.3, color='#262A2E', transform=ax.transAxes)

    # A1 legend (figure-level)
    fig.text(0.28, 0.975, 'Norm improves', fontsize=6.5, color='#262A2E', ha='center', va='bottom')
    fig.text(0.43, 0.975, 'No meaningful norm change', fontsize=6.5, color='#262A2E', ha='center', va='bottom')
    fig.text(0.58, 0.975, 'Norm worsens', fontsize=6.5, color='#262A2E', ha='center', va='bottom')
    # Color swatches via patches
    swatch_y = 0.962
    for i, (x, c) in enumerate([(0.24, C_IMPROVE), (0.435, C_NOCHANGE), (0.565, C_WORSEN)]):
        ax_sw = fig.add_axes([x, swatch_y, 0.04, 0.012])
        ax_sw.set_axis_off()
        ax_sw.add_patch(plt.Rectangle((0,0), 1, 1, facecolor=c, edgecolor='none'))

    # A2: RD plot on right column
    all_rds = []
    for res in a2_data:
        for bb in BACKBONE_ORDER:
            rd = res['bb_rds'].get(bb, np.nan)
            if not np.isnan(rd):
                all_rds.append(abs(rd))
            # Condition range
            for cond in CONDITION_ORDER:
                crd = res['cond_rds'].get(bb, {}).get(cond, {}).get('rd', np.nan)
                if not np.isnan(crd):
                    all_rds.append(abs(crd))
            # CI
            if not res['is_learning'] and 'bb_ci' in res:
                ci = res['bb_ci'].get(bb, (np.nan, np.nan))
                for v in ci:
                    if not np.isnan(v): all_rds.append(abs(v))

    M = max(20, int(np.ceil(max(all_rds) / 10)) * 10) if all_rds else 20

    for ri, res in enumerate(a2_data):
        gs_row = 3 if ri == 2 else ri
        ax = fig.add_subplot(gs[gs_row, 1])
        is_learn = res['is_learning']

        # Zero line
        ax.axvline(0, color='#6F767D', linewidth=0.7, zorder=1)
        ax.grid(True, axis='x', alpha=0.25, color='#E6E8EB', linewidth=0.35)

        y_positions = []
        for bi, bb in enumerate(BACKBONE_ORDER):
            rd = res['bb_rds'].get(bb, np.nan)
            if np.isnan(rd): continue
            y = -bi  # negative so top = first backbone
            y_positions.append(y)

            # Condition range
            cond_rds_list = [res['cond_rds'][bb][c]['rd'] for c in CONDITION_ORDER
                            if not np.isnan(res['cond_rds'][bb][c]['rd'])]
            if len(cond_rds_list) >= 3:
                lo, hi = min(cond_rds_list), max(cond_rds_list)
                ax.plot([lo, hi], [y, y], color=BB_COLORS[bb], linewidth=0.55, alpha=0.30, zorder=2)

            # CI (Negotiation only)
            if not is_learn and 'bb_ci' in res:
                ci = res['bb_ci'].get(bb, (np.nan, np.nan))
                if not np.isnan(ci[0]) and not np.isnan(ci[1]):
                    ax.plot([ci[0], ci[1]], [y, y], color=BB_COLORS[bb], linewidth=1.15, alpha=0.88, zorder=3)

            # Point
            marker = BB_MARKERS[bb]
            face = 'none' if is_learn else BB_COLORS[bb]
            edge = BB_COLORS[bb]
            ax.plot(rd, y, marker=marker, color=edge, markerfacecolor=face,
                    markersize=7, markeredgewidth=0.9, zorder=4)

            # Label
            ax.text(-M*1.02, y, bb, ha='right', va='center', fontsize=6.5, color='#262A2E')

        ax.set_xlim(-M, M)
        ax.set_ylim(-len(BACKBONE_ORDER)+0.5, 0.5)
        ax.set_yticks([])

        xt = np.arange(-M, M+0.1, M/2)
        ax.set_xticks(xt)
        ax.set_xticklabels([f'{int(t)}' for t in xt], fontsize=6.5)

        if ri < 2:
            ax.set_xticklabels([])

        for s in ['top','right','left']: ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color('#6F767D')
        ax.spines['bottom'].set_linewidth(0.5)

    # Panel labels
    fig.text(0.008, 0.97, 'A1', fontsize=9, fontweight='bold', color='#262A2E', va='top')
    fig.text(0.008, 0.97, 'A2', fontsize=9, fontweight='bold', color='#262A2E', va='top',
             transform=fig.transFigure)  # Will fix positioning
    # Actually just use figure coordinates
    fig.text(0.52, 0.97, 'A2', fontsize=9, fontweight='bold', color='#262A2E', va='top', ha='left')

    # A1 / A2 sub-titles
    fig.text(0.08, 0.96, 'Among acceptance-\nimproving revisions', fontsize=7.5,
             fontweight='semibold', color='#262A2E', va='top', ha='left')
    fig.text(0.62, 0.96, 'Additional probability of\nnormative improvement\nwhen acceptance improves (pp)',
             fontsize=7.5, fontweight='semibold', color='#262A2E', va='top', ha='left')

    # Save
    for ext in ["pdf","png","svg"]:
        path = OUT_DIR / f"figureV_v2_acceptance_norm_coupling.{ext}"
        fig.savefig(path, dpi=600 if ext=="png" else 300, bbox_inches="tight")
        print(f"Saved {path.name} ({path.stat().st_size/1024:.1f} KB)")
    plt.close()


# =====================================================================
def main():
    print("="*60)
    print("Figure V v2: Acceptance–Norm Coupling")
    print("="*60)

    print("\n[1] Loading Negotiation...")
    neg_df = load_negotiation()
    print(f"  {len(neg_df)} episodes")

    print("[2] Loading Learning...")
    learn_df = load_learning()
    print(f"  {len(learn_df)} transitions")

    print("[3] Computing A1 & A2...")
    a2_data = compute_a1_a2(neg_df, learn_df)

    print("[4] Bootstrapping Negotiation CI...")
    a2_data = bootstrap_rd(neg_df, learn_df, a2_data)

    print("[5] Drawing figure...")
    draw_figure(a2_data)

    # Print summary
    print("\n=== A1 Summary ===")
    for res in a2_data:
        comp = res['overall_comp']
        print(f"  {res['setting']}: ↑{comp['p_up']:.0%} ≈{comp['p_eq']:.0%} ↓{comp['p_down']:.0%}  "
              f"(A↑={res['n_gain_raw']}/{res['n_total_raw']})")

    print("\n=== A2 RD (pp) ===")
    for res in a2_data:
        print(f"  {res['setting']}:")
        for bb in BACKBONE_ORDER:
            rd = res['bb_rds'].get(bb, np.nan)
            print(f"    {bb:10s}: {rd:+.1f} pp")

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
