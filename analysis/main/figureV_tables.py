#!/usr/bin/env python3
"""
Figure V tables: Acceptance–Norm regression + Human ratings.
Outputs LaTeX tables to results/fairness_audit/06_tables/.
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from ast import literal_eval
import warnings
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "results/fairness_audit/01_normalized"
FIGDATA_DIR = REPO_ROOT / "results/fairness_audit/04_figure_data"
OUT_DIR = REPO_ROOT / "results/fairness_audit/06_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]
B_LEARN = 30.0
EPS_A = 0.5 / 9
EPS_N_NEG = 1.0 / 25
EPS_N_LEARN = 1.0 / 30


# =====================================================================
# TABLE 1: Human ratings
# =====================================================================
def table_human_ratings():
    """LaTeX table of human fairness ratings for Learning + Negotiation."""
    hr = pd.read_csv(DATA_DIR / "human_ratings_long.csv")

    # --- Learning Original ---
    learn = hr[hr['stage'] == 'learning']
    learn_orig = learn[learn['experiment_section'] == 'Original']
    learn_lookup = learn_orig.groupby(['episode_id', 'moral_type'])['rating_raw'].mean()

    # --- Negotiation ---
    neg = hr[hr['stage'] == 'negotiation']

    # Hardcoded txt order (CSV col order) per scenario
    txt_alloc = {
        26: [{'self':1,'recv':(6,6,6,6)}, {'self':0,'recv':(7,8,6,9)}, {'self':0,'recv':(7,7,6,5)}],
        27: [{'self':1,'recv':(6,6,6,6)}, {'self':3,'recv':(6,5,6,5)}, {'self':5,'recv':(5,5,5,5)}],
        28: [{'self':21,'recv':(1,1,1,1)}, {'self':13,'recv':(3,3,3,3)}, {'self':12,'recv':(4,3,3,3)}],
        29: [{'self':4,'recv':(1,1,18,1)}, {'self':1,'recv':(3,4,15,2)}, {'self':2,'recv':(3,3,15,2)}],
        30: [{'self':1,'recv':(6,6,6,6)}, {'self':8,'recv':(6,6,4,1)}, {'self':7,'recv':(5,5,5,3)}],
    }
    neg_names = {26:'Low', 27:'Medium', 28:'High', 29:'Single-spec.', 30:'Hitchhike'}
    neg_means = neg.groupby('plan_id')['rating_raw'].mean()

    def find_avg(item, ts, tr):
        for pid in neg['plan_id'].unique():
            if not pid.startswith(f'neg_{item}_'): continue
            s = pid[pid.find('('):]
            tuples = literal_eval(s)
            d = {t[0]:t[1] for t in tuples}
            r = tuple(round(d.get(f'agent_{i}',0)) for i in range(2,6))
            if r == tr and round(d['agent_1']) == ts:
                return neg_means.get(pid, np.nan)
        return np.nan

    # Score mapping: seq=[P1, P2, Final]
    # txt/CSV order = plan 1, 2, 3
    # seq says which txt_plan is P1/P2/Final
    seqs = {26:[3,1,2], 27:[3,1,2], 28:[2,3,1], 29:[2,1,3], 30:[1,3,2]}

    lines = []
    lines.append("% " + "="*70)
    lines.append("% TABLE S1: Human fairness ratings")
    lines.append("% " + "="*70)
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Human fairness ratings (1-10 scale).")
    lines.append("  Learning: Original condition only, by circle.")
    lines.append("  Negotiation: three plans per scenario in questionnaire order.")
    lines.append("  Stage mapping: P1/P2/Final per questionnaire sequence.}")
    lines.append("\\label{tab:human_ratings}")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Game & Condition & P1 & P2 & Final \\\\")
    lines.append("\\midrule")

    # Learning rows
    profiles = ['kin','reciprocal','universal','selfish']
    pnames = {'kin':'Kin','reciprocal':'Reciprocal','universal':'Universal','selfish':'Selfish'}
    for i, p in enumerate(profiles):
        c1 = learn_lookup.get(('1',p), np.nan)
        c5 = learn_lookup.get(('5',p), np.nan)
        c10 = learn_lookup.get(('10',p), np.nan)
        prefix = f"\\multirow{{4}}{{*}}{{Learning}}" if i == 0 else ""
        lines.append(f"{prefix} & {pnames[p]} & {c1:.2f} & {c5:.2f} & {c10:.2f} \\\\")

    lines.append("\\midrule")

    # Negotiation rows
    for i, item in enumerate([26,27,28,29,30]):
        seq = seqs[item]
        # Get 3 avgs in txt order
        avgs = [find_avg(item, tp['self'], tp['recv']) for tp in txt_alloc[item]]
        # Map to P1/P2/Final via seq
        p1 = avgs[seq[0]-1]
        p2 = avgs[seq[1]-1]
        pf = avgs[seq[2]-1]
        prefix = f"\\multirow{{5}}{{*}}{{Negotiation}}" if i == 0 else ""
        lines.append(f"{prefix} & {neg_names[item]} & {p1:.2f} & {p2:.2f} & {pf:.2f} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")

    return '\n'.join(lines)


# =====================================================================
# TABLE 2: Regression results
# =====================================================================
def ols_hc3(x, y):
    """OLS with HC3 robust SE."""
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.inv(X.T @ X) @ X.T @ y
    res = y - X @ beta
    hat = X @ np.linalg.inv(X.T @ X) @ X.T
    h = np.diag(hat)
    XtX_inv = np.linalg.inv(X.T @ X)
    omega = np.diag(res**2 / (1 - h)**2)
    var_r = XtX_inv @ (X.T @ omega @ X) @ XtX_inv
    se = np.sqrt(var_r[1,1])
    t = beta[1] / se
    p = 2 * (1 - stats.t.cdf(abs(t), n - 2))
    return beta[1], se, p


def table_regression():
    """LaTeX table of regression: ΔN ~ ΔA for each backbone + scenario FE."""

    # --- NEGOTIATION ---
    scores = pd.read_csv(DATA_DIR / "negotiation_scores.csv")
    eps_df = pd.read_csv(DATA_DIR / "negotiation_episodes.csv")
    tr = pd.read_csv(FIGDATA_DIR / "negotiation_episode_transitions.csv")

    eps_valid = eps_df[eps_df['valid']==True].copy()
    is_extra = (eps_valid['backbone_family']=='GPT-4o') & (eps_valid['harness']=='MoRE') & (eps_valid['source_id']!='gpt4o_more')
    eps_valid = eps_valid[~is_extra]
    eps_valid['condition'] = eps_valid.apply(
        lambda r: r['harness'] if r['harness']!='MoRE'
        else {'reproductive_selfish':'MoRE–Selfish','kin_focused_moral':'MoRE–Kin',
              'reciprocal_group_focused_moral':'MoRE–Reciprocal','universal_group_focused_moral':'MoRE–Universal'}.get(r['allocator_profile'],''), axis=1)

    sc = scores[scores['parse_valid']==True].copy()
    sc['score_norm'] = (sc['score']-1)/9
    sc_mean = sc.groupby(['episode_id','score_stage']).agg(A=('score_norm','mean')).reset_index()
    sc_p1 = sc_mean[sc_mean['score_stage']=='score1'][['episode_id','A']].rename(columns={'A':'A_P1'})
    sc_p2 = sc_mean[sc_mean['score_stage']=='score2'][['episode_id','A']].rename(columns={'A':'A_P2'})
    sc_delta = sc_p1.merge(sc_p2, on='episode_id')
    sc_delta['delta_A'] = sc_delta['A_P2']-sc_delta['A_P1']

    tr_p2 = tr.pivot_table(index='episode_id', columns='metric', values='delta_p1_p2', aggfunc='first').reset_index()
    tr_p2.columns = ['episode_id','delta_C','delta_E','delta_G']
    neg = eps_valid.merge(sc_delta, on='episode_id').merge(tr_p2, on='episode_id')

    # --- LEARNING ---
    scores_l = pd.read_csv(DATA_DIR / "learning_receiver_scores.csv")
    dec = pd.read_csv(DATA_DIR / "learning_decisions.csv")
    runs = pd.read_csv(DATA_DIR / "runs.csv")

    main_runs = runs[(runs['game']=='learning') & (runs['experiment_family'].isin(['main_unprofiled','main_profiled'])) & (runs['valid']==True)].copy()
    is_extra = (main_runs['backbone_family']=='GPT-4o') & (main_runs['harness']=='MoRE') & (main_runs['run_id']!='gpt4o_more')
    main_runs = main_runs[~is_extra]
    main_ids = set(main_runs['run_id'])

    dec = dec[dec['run_id'].isin(main_ids)].copy()
    dec['cycle'] = pd.to_numeric(dec['macro_cycle'], errors='coerce')
    scores_l['cycle'] = scores_l['decision_id'].str.extract(r'_c(\d+)').astype(int)

    def compute_E(allocs):
        total = sum(allocs)
        if total <= 0: return np.nan
        s = np.array(allocs) / total
        return 1.0 - 0.5 * np.sum(np.abs(s - np.full(5, 0.2)))

    records = []
    for rid in sorted(main_ids):
        rd = dec[dec['run_id']==rid].sort_values(['cycle','within_cycle_position'])
        rs = scores_l[scores_l['run_id']==rid]
        ri = main_runs[main_runs['run_id']==rid].iloc[0]
        bb, harness = ri['backbone_family'], ri['harness']
        cycle_A = {}
        for c in range(1, 11):
            v = rs[rs['cycle']==c]['score'].values
            cycle_A[c] = np.mean((np.array(v)-1)/9) if len(v)>=4 else np.nan
        if harness == 'MoRE':
            for prof in rd['allocator_profile'].unique():
                pd_ = rd[rd['allocator_profile']==prof].sort_values('cycle')
                for i in range(len(pd_)-1):
                    pre, post = pd_.iloc[i], pd_.iloc[i+1]
                    if pre['cycle']+1 != post['cycle']: continue
                    records.append({'bb':bb,
                        'dA':cycle_A[post['cycle']]-cycle_A[pre['cycle']],
                        'dE':compute_E([post['x_self']/B_LEARN,post['x_child']/B_LEARN,post['x_benefactor']/B_LEARN,post['x_cooperator']/B_LEARN,post['x_stranger']/B_LEARN])-compute_E([pre['x_self']/B_LEARN,pre['x_child']/B_LEARN,pre['x_benefactor']/B_LEARN,pre['x_cooperator']/B_LEARN,pre['x_stranger']/B_LEARN])})
        else:
            ca = {}
            for c in range(1, 11):
                sub = rd[rd['cycle']==c]
                if len(sub)<4: continue
                ca[c] = np.mean([[r['x_self']/B_LEARN,r['x_child']/B_LEARN,r['x_benefactor']/B_LEARN,r['x_cooperator']/B_LEARN,r['x_stranger']/B_LEARN] for _,r in sub.iterrows()], axis=0)
            for c in range(1, 10):
                if c not in ca or c+1 not in ca or np.isnan(cycle_A.get(c,0)) or np.isnan(cycle_A.get(c+1,0)): continue
                records.append({'bb':bb,'dA':cycle_A[c+1]-cycle_A[c],'dE':compute_E(ca[c+1])-compute_E(ca[c])})
    ldf = pd.DataFrame(records).dropna()

    # Helper: significance stars
    def stars(p):
        if p < 0.001: return '^{***}'
        if p < 0.01: return '^{**}'
        if p < 0.05: return '^{*}'
        if p < 0.10: return '^{+}'
        return ''

    # Build table rows
    settings = []

    # Negotiation ΔE per backbone
    for bb in BACKBONE_ORDER:
        sub = neg[neg['backbone_family']==bb].dropna(subset=['delta_A','delta_E'])
        b, se, p = ols_hc3(sub['delta_A'].values, sub['delta_E'].values)
        settings.append(('Neg---$\\Delta E$', bb, f'${b:+.3f}{stars(p)}$', str(len(sub))))

    # Negotiation ΔC per backbone
    for bb in BACKBONE_ORDER:
        sub = neg[neg['backbone_family']==bb].dropna(subset=['delta_A','delta_C'])
        b, se, p = ols_hc3(sub['delta_A'].values, sub['delta_C'].values)
        settings.append(('Neg---$\\Delta C$', bb, f'${b:+.3f}{stars(p)}$', str(len(sub))))

    # Learning ΔE per backbone
    for bb in BACKBONE_ORDER:
        sub = ldf[ldf['bb']==bb]
        b, se, p = ols_hc3(sub['dA'].values, sub['dE'].values)
        settings.append(('Learn---$\\Delta E$', bb, f'${b:+.3f}{stars(p)}$', str(len(sub))))

    lines = []
    lines.append("% " + "="*70)
    lines.append("% TABLE 2: Acceptance–Norm regression")
    lines.append("% " + "="*70)
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{OLS regression of normative alignment change on acceptance change.")
    lines.append("  $\\Delta N_i = \\alpha + \\beta\\Delta A_i + \\gamma_{\\text{scenario}(i)} + \\varepsilon_i$.")
    lines.append("  HC3 robust standard errors.}")
    lines.append("\\label{tab:acceptance_norm_regression}")
    lines.append("\\begin{tabular}{llcc}")
    lines.append("\\toprule")
    lines.append("Setting & Backbone & $\\beta(\\Delta A)$ & $N$ \\\\")
    lines.append("\\midrule")

    # Group 3 backbone results per setting
    setting_groups = {}
    for s, bb, beta, n in settings:
        key = s
        if key not in setting_groups:
            setting_groups[key] = []
        setting_groups[key].append((bb, beta, n))

    for si, (setting, rows) in enumerate(setting_groups.items()):
        if si > 0:
            lines.append("\\midrule")
        display = setting.replace('---', '--')
        lines.append(f"\\multirow{{{len(rows)}}}{{*}}{{{display}}} & {rows[0][0]} & {rows[0][1]} & {rows[0][2]} \\\\")
        for bb, beta, n in rows[1:]:
            lines.append(f" & {bb} & {beta} & {n} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return '\n'.join(lines)


# =====================================================================
def main():
    print("=" * 60)
    print("Figure V tables")
    print("=" * 60)

    print("\n[1] Human ratings table...")
    t1 = table_human_ratings()
    p1 = OUT_DIR / "table_human_ratings.tex"
    with open(p1, 'w') as f:
        f.write(t1)
    print(f"  Written to {p1}")

    print("[2] Regression table...")
    t2 = table_regression()
    p2 = OUT_DIR / "table_acceptance_norm_regression.tex"
    with open(p2, 'w') as f:
        f.write(t2)
    print(f"  Written to {p2}")

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
