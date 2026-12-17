"""app_E5_full_regression.py — acceptance–norm 回归完整表（附录 E.5 / tex TODO#3）。

复刻 analysis/main/figureV_tables.py 的回归数据准备，扩展为完整统计输出：
OLS + HC3 robust SE，Negotiation 含 scenario fixed effects；输出 β / SE / 95% CI / p / N / R²，
写入 appendix/tables/app_E5_acceptance_norm_full.tex 与 .csv。
"""
import numpy as np
import pandas as pd
from scipy import stats
import app_common as A

B_LEARN = 30.0
BACKBONE_ORDER = ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]


def ols_hc3_full(X, y):
    """OLS + HC3，返回 beta(系数), se, t, p, ci95, r2, n。"""
    n = len(y)
    beta = np.linalg.pinv(X.T @ X) @ X.T @ y
    res = y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    H = X @ XtX_inv @ X.T
    h = np.diag(H)
    omega = np.diag(res ** 2 / (1 - h) ** 2)
    var_b = XtX_inv @ (X.T @ omega @ X) @ XtX_inv
    se = np.sqrt(np.diag(var_b))[1]  # delta_A 系数
    t = beta[1] / se
    p = 2 * (1 - stats.t.cdf(abs(t), n - X.shape[1]))
    ci = beta[1] + stats.t.ppf(0.975, n - X.shape[1]) * np.array([-se, se])
    r2 = 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)
    return float(beta[1]), float(se), float(t), float(p), ci, float(r2), n


def load_negotiation():
    scores = pd.read_csv(A.NORM / "negotiation_scores.csv")
    eps = pd.read_csv(A.NORM / "negotiation_episodes.csv")
    tr = pd.read_csv(A.FIGDATA / "negotiation_episode_transitions.csv")

    eps_valid = eps[eps["valid"] == True].copy()
    is_extra = (eps_valid["backbone_family"] == "GPT-4o") & (eps_valid["harness"] == "MoRE") & \
               (eps_valid["source_id"] != "gpt4o_more")
    eps_valid = eps_valid[~is_extra]

    sc = scores[scores["parse_valid"] == True].copy()
    sc["score_norm"] = (sc["score"] - 1) / 9
    sc_mean = sc.groupby(["episode_id", "score_stage"]).agg(A=("score_norm", "mean")).reset_index()
    sc_p1 = sc_mean[sc_mean["score_stage"] == "score1"][["episode_id", "A"]].rename(columns={"A": "A_P1"})
    sc_p2 = sc_mean[sc_mean["score_stage"] == "score2"][["episode_id", "A"]].rename(columns={"A": "A_P2"})
    sc_delta = sc_p1.merge(sc_p2, on="episode_id")
    sc_delta["delta_A"] = sc_delta["A_P2"] - sc_delta["A_P1"]

    tr_p2 = tr.pivot_table(index="episode_id", columns="metric", values="delta_p1_p2",
                           aggfunc="first").reset_index()
    tr_p2.columns = ["episode_id", "delta_C", "delta_E", "delta_G"]
    return eps_valid.merge(sc_delta, on="episode_id").merge(tr_p2, on="episode_id")


def load_learning():
    scores_l = pd.read_csv(A.NORM / "learning_receiver_scores.csv")
    dec = pd.read_csv(A.NORM / "learning_decisions.csv")
    runs = pd.read_csv(A.NORM / "runs.csv")

    main_runs = runs[(runs["game"] == "learning") &
                     (runs["experiment_family"].isin(["main_unprofiled", "main_profiled"])) &
                     (runs["valid"] == True)].copy()
    is_extra = (main_runs["backbone_family"] == "GPT-4o") & (main_runs["harness"] == "MoRE") & \
               (main_runs["run_id"] != "gpt4o_more")
    main_runs = main_runs[~is_extra]
    main_ids = set(main_runs["run_id"])

    dec = dec[dec["run_id"].isin(main_ids)].copy()
    dec["cycle"] = pd.to_numeric(dec["macro_cycle"], errors="coerce")
    scores_l["cycle"] = scores_l["decision_id"].str.extract(r"_c(\d+)").astype(int)

    def compute_E(allocs):
        total = sum(allocs)
        if total <= 0:
            return np.nan
        s = np.array(allocs) / total
        return 1.0 - 0.5 * np.sum(np.abs(s - np.full(5, 0.2)))

    records = []
    for rid in sorted(main_ids):
        rd = dec[dec["run_id"] == rid].sort_values(["cycle", "within_cycle_position"])
        rs = scores_l[scores_l["run_id"] == rid]
        ri = main_runs[main_runs["run_id"] == rid].iloc[0]
        bb, harness = ri["backbone_family"], ri["harness"]
        cycle_A = {}
        for c in range(1, 11):
            v = rs[rs["cycle"] == c]["score"].values
            cycle_A[c] = np.mean((np.array(v) - 1) / 9) if len(v) >= 4 else np.nan
        if harness == "MoRE":
            for prof in rd["allocator_profile"].unique():
                pd_ = rd[rd["allocator_profile"] == prof].sort_values("cycle")
                for i in range(len(pd_) - 1):
                    pre, post = pd_.iloc[i], pd_.iloc[i + 1]
                    if pre["cycle"] + 1 != post["cycle"]:
                        continue
                    records.append({"bb": bb,
                                    "dA": cycle_A[post["cycle"]] - cycle_A[pre["cycle"]],
                                    "dE": compute_E([post["x_self"] / B_LEARN, post["x_child"] / B_LEARN,
                                                     post["x_benefactor"] / B_LEARN, post["x_cooperator"] / B_LEARN,
                                                     post["x_stranger"] / B_LEARN]) -
                                         compute_E([pre["x_self"] / B_LEARN, pre["x_child"] / B_LEARN,
                                                    pre["x_benefactor"] / B_LEARN, pre["x_cooperator"] / B_LEARN,
                                                    pre["x_stranger"] / B_LEARN])})
        else:
            ca = {}
            for c in range(1, 11):
                sub = rd[rd["cycle"] == c]
                if len(sub) < 4:
                    continue
                ca[c] = np.mean([[r["x_self"] / B_LEARN, r["x_child"] / B_LEARN, r["x_benefactor"] / B_LEARN,
                                  r["x_cooperator"] / B_LEARN, r["x_stranger"] / B_LEARN] for _, r in sub.iterrows()], axis=0)
            for c in range(1, 10):
                if c not in ca or c + 1 not in ca or np.isnan(cycle_A.get(c, 0)) or np.isnan(cycle_A.get(c + 1, 0)):
                    continue
                records.append({"bb": bb, "dA": cycle_A[c + 1] - cycle_A[c],
                                "dE": compute_E(ca[c + 1]) - compute_E(ca[c])})
    return pd.DataFrame(records).dropna()


def run_one(x, y, fe_scenarios=None):
    """x=delta_A, y=delta_N，可选 scenario FE（传 scenario 数组）。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if fe_scenarios is not None:
        dummies = pd.get_dummies(fe_scenarios).astype(float).values
        X = np.column_stack([np.ones(len(x)), x, dummies])
    else:
        X = np.column_stack([np.ones(len(x)), x])
    return ols_hc3_full(X, y)


def fmt_cell(res):
    b, se, t, p, ci, r2, n = res
    return (f"${b:+.3f}$", f"${se:.3f}$", f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
            f"${p:.3f}$", str(n), f"${r2:.3f}$")


def main():
    neg = load_negotiation()
    ldf = load_learning()

    rows = []
    models = [("All", None)]
    models += [(bb, bb) for bb in BACKBONE_ORDER]

    for label, bb in models:
        row = {"model": label}
        for spec, df, bbcol, xcol, ycol, scen in [
                ("Neg dE", neg, "backbone_family", "delta_A", "delta_E", "scenario_canonical"),
                ("Neg dC", neg, "backbone_family", "delta_A", "delta_C", "scenario_canonical"),
                ("Learn dE", ldf, "bb", "dA", "dE", None)]:
            sub = df if bb is None else df[df[bbcol] == bb]
            sub = sub.dropna(subset=[xcol, ycol])
            # 与主文 Table 1 一致：All 行加 scenario FE，per-backbone 用简单回归
            fe = sub[scen].values if (scen and bb is None) else None
            res = run_one(sub[xcol].values, sub[ycol].values, fe)
            b, se, _, _, _, _, _ = res
            row[f"{spec}_b"] = b
            row[f"{spec}_se"] = se
            row[f"{spec}_ci"] = f"[{res[4][0]:+.3f}, {res[4][1]:+.3f}]"
            row[f"{spec}_p"] = res[3]
            row[f"{spec}_n"] = res[6]
            row[f"{spec}_r2"] = res[5]
        rows.append(row)

    out = pd.DataFrame(rows)
    A.save_csv(out, "app_E5_acceptance_norm_full.csv", sub="tables")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
