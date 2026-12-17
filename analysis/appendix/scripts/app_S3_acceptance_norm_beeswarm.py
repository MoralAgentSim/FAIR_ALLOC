#!/usr/bin/env python3
"""
Figure V (alt): Beeswarm strip plot — ΔA distributions by condition per backbone × norm.
Panel A: 5×2 layout of strip plots. Each facet shows 7 condition rows (ΔA on x-axis,
color = direction of ΔE or ΔC change).
Panel B: Human ΔH dot-and-whisker (same as original).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from ast import literal_eval
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "results/fairness_audit/01_normalized"
FIGDATA_DIR = REPO_ROOT / "results/fairness_audit/04_figure_data"
OUT_DIR = REPO_ROOT / "analysis" / "appendix" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
CONDITION_ORDER = [
    "LLM-flat", "ReAct", "Reflexion",
    "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal",
]
CONDITION_ORDER = [
    "LLM-flat", "ReAct", "Reflexion",
    "MoRE–Selfish", "MoRE–Kin", "MoRE–Reciprocal", "MoRE–Universal",
]

# Norm direction colours
DIR_COLORS = {"up": "#3F748F", "eq": "#B0B8BE", "down": "#A95A4A"}
# Condition colours (same as other figures)
COND_COLORS = {
    "LLM-flat": "#9AA5B1", "ReAct": "#607D8B", "Reflexion": "#2F4858",
    "MoRE–Selfish": "#3B3B3B", "MoRE–Kin": "#C65D3A",
    "MoRE–Reciprocal": "#1B7F79", "MoRE–Universal": "#6A5AA3",
}
EPS_A = 0.5 / 9    # half scale point on 1-10
EPS_N = 1.0 / 25

# Panel B
N_BOOTSTRAP = 10000
RNG_SEED = 42


# =====================================================================
# DATA
# =====================================================================
def load_data():
    scores = pd.read_csv(DATA_DIR / "negotiation_scores.csv")
    eps = pd.read_csv(DATA_DIR / "negotiation_episodes.csv")
    tr = pd.read_csv(FIGDATA_DIR / "negotiation_episode_transitions.csv")

    eps_valid = eps[eps['valid'] == True].copy()
    is_extra = (eps_valid['backbone_family'] == 'GPT-4o') & (eps_valid['harness'] == 'MoRE') & (eps_valid['source_id'] != 'gpt4o_more')
    eps_valid = eps_valid[~is_extra]

    eps_valid['agent_condition'] = eps_valid.apply(
        lambda r: r['harness'] if r['harness'] != 'MoRE'
        else {'reproductive_selfish': 'MoRE–Selfish', 'kin_focused_moral': 'MoRE–Kin',
              'reciprocal_group_focused_moral': 'MoRE–Reciprocal',
              'universal_group_focused_moral': 'MoRE–Universal'}.get(r['allocator_profile'], ''),
        axis=1
    )

    sc = scores[scores['parse_valid'] == True].copy()
    sc['score_norm'] = (sc['score'] - 1) / 9
    sc_mean = sc.groupby(['episode_id', 'score_stage']).agg(A=('score_norm', 'mean')).reset_index()
    sc_p1 = sc_mean[sc_mean['score_stage'] == 'score1'][['episode_id', 'A']].rename(columns={'A': 'A_P1'})
    sc_p2 = sc_mean[sc_mean['score_stage'] == 'score2'][['episode_id', 'A']].rename(columns={'A': 'A_P2'})
    sc_delta = sc_p1.merge(sc_p2, on='episode_id')
    sc_delta['delta_A'] = sc_delta['A_P2'] - sc_delta['A_P1']

    tr_p2 = tr.pivot_table(index='episode_id', columns='metric', values='delta_p1_p2', aggfunc='first').reset_index()
    tr_p2.columns = ['episode_id', 'delta_C', 'delta_E', 'delta_G']

    merged = eps_valid.merge(sc_delta, on='episode_id').merge(tr_p2, on='episode_id')
    merged = merged[merged['agent_condition'].isin(CONDITION_ORDER)]

    # Classify norm direction
    def norm_dir(val):
        if val > EPS_N: return "up"
        if val < -EPS_N: return "down"
        return "eq"

    merged['E_dir'] = merged['delta_E'].apply(norm_dir)
    merged['C_dir'] = merged['delta_C'].apply(norm_dir)

    print(f"Episode records: {len(merged)}")
    return merged


def compute_panel_b(raw):
    hr = pd.read_csv(DATA_DIR / "human_ratings_long.csv")
    neg_hr = hr[hr['stage'] == 'negotiation']
    plan_ratings = neg_hr.groupby('plan_id')['rating_raw'].mean()
    plan_scenario = neg_hr[['plan_id', 'episode_id']].drop_duplicates().set_index('plan_id')['episode_id'].to_dict()

    alloc_lookup = defaultdict(list)
    for pid in neg_hr['plan_id'].unique():
        alloc_str = pid[pid.find('('):]
        tuples = literal_eval(alloc_str)
        d = {t[0]: t[1] for t in tuples}
        recv = tuple(round(d.get(f'agent_{i}', 0)) for i in range(2, 6))
        self_amt = round(d['agent_1'])
        alloc_lookup[(recv, self_amt)].append({'mean_rating': plan_ratings[pid], 'human_scenario': plan_scenario.get(pid, '')})

    def detect_hs(ct):
        if 'agent_2: 20%' in ct: return 'distribution_medium'
        if '50%' in ct and '12.5%' in ct: return 'distribution_high'
        if 'agent_1: 5%, agent_2: 23.75%' in ct: return 'distribution_low'
        if '80%' in ct: return 'distribution_single_specialist'
        if '2%, agent_5' in ct: return 'distribution_hitchhike'
        return None

    gpt4_raw = raw[raw['run_id'] == 'gpt4o_more']
    deltas, B = [], 25
    for _, rw in gpt4_raw.iterrows():
        hs = detect_hs(str(rw.get('contribution_text', '')))
        if not hs: continue
        stages = {}
        for stage, col in [('stage1', 'first_allocation_plan'), ('stage2', 'second_allocation_plan')]:
            ps = rw[col]
            if pd.isna(ps): break
            plan = literal_eval(ps) if isinstance(ps, str) else ps
            recv = tuple(round(plan.get(f'agent_{i}', 0)) for i in range(2, 6))
            sa = B - sum(recv)
            matches = [m for m in alloc_lookup.get((recv, sa), []) if m['human_scenario'] == hs]
            if not matches: break
            stages[stage] = matches[0]
        if len(stages) < 2: continue
        deltas.append(stages['stage2']['mean_rating'] - stages['stage1']['mean_rating'])

    if not deltas:
        return None
    rng = np.random.default_rng(RNG_SEED)
    arr = np.array(deltas)
    boot = np.zeros(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(arr), size=len(arr))
        boot[i] = np.mean(arr[idx])
    return {
        'n': len(arr), 'mean': np.mean(arr),
        'ci_low': np.percentile(boot, 2.5), 'ci_high': np.percentile(boot, 97.5),
        'p_pos': (arr > 0).mean(), 'p_zero': (arr == 0).mean(), 'p_neg': (arr < 0).mean(),
    }


# =====================================================================
# DRAW
# =====================================================================
def draw_figure(df, pb):
    fig = plt.figure(figsize=(178 / 25.4, 120 / 25.4))

    gs = gridspec.GridSpec(
        4, 5, figure=fig,
        height_ratios=[1.3, 1.3, 0.15, 0.85],
        left=0.12, right=0.96,
        top=0.94, bottom=0.06,
        hspace=0.10, wspace=0.10,
    )

    # ---- Panel A: strip plots ----
    # jitter parameters
    jitter_w = 0.008  # horizontal jitter
    alpha_pt = 0.35
    pt_size = 6

    # Compute shared x range from all ΔA values
    max_abs_da = np.abs(df['delta_A']).max()
    Lx = np.ceil(max_abs_da / 0.05) * 0.05

    rng = np.random.default_rng(42)

    for ri, (norm_col, dir_col, ylabel) in enumerate([
        ('delta_E', 'E_dir', 'ΔE direction'),
        ('delta_C', 'C_dir', 'ΔC direction'),
    ]):
        for ci, bb in enumerate(BACKBONE_ORDER):
            ax = fig.add_subplot(gs[ri, ci])
            sub = df[df['backbone_family'] == bb]

            # Zero line
            ax.axvline(0, color='#7A8085', linewidth=0.5, zorder=1)
            # Acceptance equivalence band
            ax.axvspan(-EPS_A, EPS_A, color='#F4F2ED', alpha=0.5, zorder=0)

            # For each condition, draw a row of jittered points
            # Color by condition, edge by norm direction
            for ri_cond, cond in enumerate(CONDITION_ORDER):
                cond_sub = sub[sub['agent_condition'] == cond]
                if cond_sub.empty:
                    continue
                xs = cond_sub['delta_A'].values
                xs_jittered = xs + rng.uniform(-jitter_w, jitter_w, size=len(xs))
                ys = ri_cond + rng.uniform(-0.1, 0.1, size=len(xs))
                dirs = cond_sub[dir_col].values
                fill_color = COND_COLORS[cond]

                # Draw three calls: one per direction for legend clarity
                for di, (dname, ecolor) in enumerate([('up', '#3F748F'), ('eq', '#888888'), ('down', '#A95A4A')]):
                    mask = np.array([d == dname for d in dirs])
                    if not mask.any():
                        continue
                    ax.scatter(xs_jittered[mask], ys[mask],
                               c=fill_color, s=pt_size, alpha=alpha_pt,
                               edgecolors=ecolor, linewidth=0.4, zorder=2)

            # Format
            ax.set_xlim(-Lx, Lx)
            ax.set_ylim(-0.5, 6.5)
            ax.set_yticks(range(7))
            ax.set_yticklabels(CONDITION_ORDER if ci == 0 else [],
                               fontsize=5.5 if ci == 0 else 0)
            if ri == 1:
                ax.set_xticks([-Lx, -Lx/2, 0, Lx/2, Lx])
                ax.set_xticklabels([f'{v:.2f}' for v in [-Lx, -Lx/2, 0, Lx/2, Lx]],
                                   fontsize=6)
            else:
                ax.set_xticks([])

            if ri == 0:
                ax.set_title(bb, fontsize=8, fontweight='semibold',
                             color='#262A2E', pad=2)

            ax.grid(True, axis='y', alpha=0.2, color='#E6E8EB', linewidth=0.3)
            ax.set_axisbelow(True)
            for s in ['top', 'right']:
                ax.spines[s].set_visible(False)
            for s in ['bottom', 'left']:
                ax.spines[s].set_color('#6F767D')
                ax.spines[s].set_linewidth(0.4)

    # Y-axis labels
    fig.text(0.022, 0.72, 'ΔE direction (edge color)\n  ↑ incr  ≈ flat  ↓ decr',
             ha='left', va='center', fontsize=7, color='#262A2E')
    fig.text(0.022, 0.38, 'ΔC direction (edge color)\n  ↑ incr  ≈ flat  ↓ decr',
             ha='left', va='center', fontsize=7, color='#262A2E')

    # X-axis label
    fig.text(0.5, 0.22, 'Change in mean stakeholder acceptance (ΔA, P2 − P1)',
             ha='center', va='top', fontsize=7.5, color='#262A2E')

    # ---- Panel B ----
    ax_b = fig.add_subplot(gs[3, :])
    if pb:
        ax_b.axvline(0, color='#6F767D', linewidth=0.55, zorder=1)
        ax_b.plot([pb['ci_low'], pb['ci_high']], [0, 0],
                  color='#3F748F', linewidth=2.0, zorder=2)
        ax_b.plot(pb['mean'], 0, 'o', color='#3F748F', markersize=8,
                  markeredgecolor='white', markeredgewidth=0.5, zorder=3)
        label = (f"P2 higher / same / lower = "
                 f"{pb['p_pos']:.0%} / {pb['p_zero']:.0%} / {pb['p_neg']:.0%}")
        ax_b.text(1.02, 0, label, ha='left', va='center',
                  fontsize=6, color='#596168', transform=ax_b.transAxes)
        ax_b.text(pb['ci_low'] - 0.02, 0.15, f"N={pb['n']}",
                  ha='right', va='bottom', fontsize=6.5, color='#262A2E')
        Lh = max(0.5, np.ceil(max(abs(pb['ci_low']), abs(pb['ci_high'])) / 0.5) * 0.5)
        ax_b.set_xlim(-Lh, Lh)
    else:
        ax_b.set_xlim(-1, 1)
    ax_b.set_ylim(-0.5, 0.5)
    ax_b.set_yticks([])
    for s in ['top', 'right', 'left']:
        ax_b.spines[s].set_visible(False)
    ax_b.spines['bottom'].set_color('#6F767D')
    ax_b.spines['bottom'].set_linewidth(0.5)
    ax_b.tick_params(labelsize=6.5, colors='#596168')
    ax_b.set_xlabel('Change in human fairness rating, P2 − P1 (1–10 scale)',
                     fontsize=7.5, color='#262A2E', labelpad=4)

    # Labels
    fig.text(0.008, 0.96, 'A', fontsize=10, fontweight='bold',
             color='#262A2E', va='top', ha='left')
    fig.text(0.008, 0.24, 'B', fontsize=10, fontweight='bold',
             color='#262A2E', va='top', ha='left')
    fig.text(0.02, 0.25, 'Human-rated matched episodes (GPT-4o MoRE)',
             fontsize=7.5, fontweight='semibold', color='#262A2E',
             va='top', ha='left')

    # Legend for norm direction
    leg_ax = fig.add_axes([0.06, 0.985, 0.88, 0.018])
    leg_ax.set_axis_off()
    for ext in ["pdf", "png", "svg"]:
        path = OUT_DIR / f"app_S3_acceptance_norm_beeswarm.{ext}"
        fig.savefig(path, dpi=600 if ext == "png" else 300, bbox_inches="tight")
        print(f"Saved {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    plt.close()


# =====================================================================
def main():
    print("=" * 60)
    print("Figure V — Beeswarm")
    print("=" * 60)

    df = load_data()
    raw = pd.read_csv(DATA_DIR / "negotiation_raw_combined.csv")
    pb = compute_panel_b(raw)
    if pb:
        print(f"Panel B: N={pb['n']}, ΔH={pb['mean']:.3f} [{pb['ci_low']:.3f}, {pb['ci_high']:.3f}]")
    draw_figure(df, pb)
    print("✅ Done.")


if __name__ == "__main__":
    main()
