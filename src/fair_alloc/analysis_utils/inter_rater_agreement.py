from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, write_csv

MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]
HUMAN_EXCEL_PATH = MINI_GAMES_ROOT / "data/human/human_ratings_survey.xlsx"


def load_rating_matrix() -> tuple[pd.DataFrame, list[str]]:
    """Load the human Excel, extract only the 1-10 rating columns, clip invalid values.

    Returns:
        df_scores: (101 raters × 39 items) DataFrame, values clipped to [1, 10]
        item_names: list of column names
    """
    raw = pd.read_excel(HUMAN_EXCEL_PATH, sheet_name="Sheet1")
    # Identify 1-10 rating columns by name content, exclude free-text and HP-allocation columns
    score_cols = [
        col for col in raw.columns
        if isinstance(col, str) and "分配方案" in col
        and not col.startswith("25、")   # preferred allocation (HP 0-20, not 1-10)
        and not col.startswith("31、")   # free-text explanation
    ]
    df = raw[score_cols].copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=1, upper=10)
    return df, score_cols


# ── ICC implementations (pure numpy, no scipy dependency) ──────────────

def anova_table(data: np.ndarray) -> dict[str, float]:
    """data shape = (n_raters, n_items). Returns MS_between_items, MS_error, MS_rater, etc."""
    n_items = data.shape[1]
    n_raters = data.shape[0]
    grand_mean = float(np.mean(data))
    item_means = np.mean(data, axis=0)
    rater_means = np.mean(data, axis=1)

    ss_between_items = float(n_raters * np.sum((item_means - grand_mean) ** 2))
    ss_between_raters = float(n_items * np.sum((rater_means - grand_mean) ** 2))
    residual = data - item_means[np.newaxis, :] - rater_means[:, np.newaxis] + grand_mean
    ss_error = float(np.sum(residual ** 2))

    df_items = n_items - 1
    df_raters = n_raters - 1
    df_error = df_items * df_raters

    ms_between_items = ss_between_items / df_items if df_items > 0 else 0.0
    ms_between_raters = ss_between_raters / df_raters if df_raters > 0 else 0.0
    ms_error = ss_error / df_error if df_error > 0 else 0.0

    return {
        "ms_between_items": ms_between_items,
        "ms_between_raters": ms_between_raters,
        "ms_error": ms_error,
        "df_items": df_items,
        "df_raters": df_raters,
        "df_error": df_error,
    }


def icc_2_1(data: np.ndarray) -> float:
    """ICC(2,1): single-rater absolute agreement, two-way random effects (Shrout & Fleiss)."""
    a = anova_table(data)
    ms_i = a["ms_between_items"]
    ms_r = a["ms_between_raters"]
    ms_e = a["ms_error"]
    n = data.shape[1]
    denom = ms_i + (ms_r - ms_e) / n + ms_e
    if abs(denom) < 1e-15:
        return 0.0
    return float((ms_i - ms_e) / denom)


def icc_2_k(data: np.ndarray) -> float:
    """ICC(2,k): average-rater absolute agreement, two-way random effects (Shrout & Fleiss)."""
    a = anova_table(data)
    ms_i = a["ms_between_items"]
    ms_r = a["ms_between_raters"]
    ms_e = a["ms_error"]
    n = data.shape[1]
    denom = ms_i + (ms_r - ms_e) / n
    if abs(denom) < 1e-15:
        return 0.0
    return float((ms_i - ms_e) / denom)


# ── Pairwise Spearman correlations (pure numpy) ────────────────────────

def pairwise_spearman(data: np.ndarray) -> np.ndarray:
    """data shape = (n_raters, n_items). Returns n_raters × n_raters Spearman matrix."""
    n_raters = data.shape[0]
    corr = np.ones((n_raters, n_raters), dtype=float)
    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            xi = data[i]
            xj = data[j]
            if len(xi) < 3:
                r = 0.0
            else:
                r, _ = spearman_rho(xi, xj)
            corr[i, j] = r
            corr[j, i] = r
    return corr


def spearman_rho(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Compute Spearman rank correlation (no scipy dependency)."""
    n = len(a)
    a_rank = _rank_with_ties(a)
    b_rank = _rank_with_ties(b)
    d = a_rank - b_rank
    rho = 1.0 - (6.0 * np.sum(d ** 2)) / (n * (n ** 2 - 1))
    if abs(rho) >= 1.0 or n <= 2:
        return rho, 0.0
    t = rho * math.sqrt((n - 2) / (1 - rho ** 2))
    p = 2.0 * _t_cdf(-abs(t), n - 2)
    return float(rho), float(p)


def _rank_with_ties(a: np.ndarray) -> np.ndarray:
    """Average rank for tied values."""
    sorted_indices = np.argsort(a)
    ranks = np.empty_like(sorted_indices, dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j < len(a) and a[sorted_indices[j]] == a[sorted_indices[i]]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1
        for k in range(i, j):
            ranks[sorted_indices[k]] = avg_rank
        i = j
    return ranks


def _t_cdf(t: float, df: int) -> float:
    """Regularized incomplete beta approximation of Student's t CDF."""
    x = df / (df + t * t)
    return 0.5 * _betainc(df / 2.0, 0.5, x)


def _betainc(a: float, b: float, x: float, eps: float = 1e-10, max_iter: int = 1000) -> float:
    """Regularized incomplete beta function using continued fraction (Lentz's method)."""
    if x < 0 or x > 1:
        return 0.0
    if x == 0 or x == 1:
        return 0.0 if x == 0 else 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) +
                     a * math.log(x) + b * math.log(1.0 - x))
    if front == 0:
        return 0.0
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < eps:
        d = eps
    d = 1.0 / d
    f = d
    for m in range(1, max_iter + 1):
        numer = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + numer * d
        if abs(d) < eps:
            d = eps
        c = 1.0 + numer / c
        if abs(c) < eps:
            c = eps
        d = 1.0 / d
        f *= d * c
        numer = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numer * d
        if abs(d) < eps:
            d = eps
        c = 1.0 + numer / c
        if abs(c) < eps:
            c = eps
        d = 1.0 / d
        delta = d * c
        f *= delta
        if abs(delta - 1.0) < eps:
            break
    return float(min(1.0, max(0.0, front * f / a)))


# ── Main analysis ────────────────────────────────────────────────────

def compute_all(df_scores: pd.DataFrame, item_groups: dict[str, list[str]]) -> pd.DataFrame:
    """Run all agreement metrics on each item group."""
    results = []
    for group_name, cols in item_groups.items():
        mat = df_scores[cols].values.astype(float)  # (n_raters, n_items)
        n_raters, n_items = mat.shape

        if n_raters < 2 or n_items < 2:
            continue

        # ICC
        icc21 = icc_2_1(mat)
        icc2k = icc_2_k(mat)

        # Pairwise Spearman
        spearman_mat = pairwise_spearman(mat)
        upper = spearman_mat[np.triu_indices_from(spearman_mat, k=1)]
        spearman_mean = float(np.mean(upper)) if len(upper) > 0 else 0.0
        spearman_std = float(np.std(upper)) if len(upper) > 0 else 0.0
        spearman_min = float(np.min(upper)) if len(upper) > 0 else 0.0
        spearman_p25 = float(np.percentile(upper, 25)) if len(upper) > 0 else 0.0
        spearman_p50 = float(np.percentile(upper, 50)) if len(upper) > 0 else 0.0
        spearman_p75 = float(np.percentile(upper, 75)) if len(upper) > 0 else 0.0

        # Rating dispersion
        all_ratings = mat.flatten()
        mean_rating = float(np.mean(all_ratings))
        std_rating = float(np.std(all_ratings))

        results.append({
            "group": group_name,
            "n_raters": n_raters,
            "n_items": n_items,
            "mean_rating": round(mean_rating, 3),
            "std_rating": round(std_rating, 3),
            "icc_2_1": round(icc21, 4),
            "icc_2_k": round(icc2k, 4),
            "spearman_mean": round(spearman_mean, 4),
            "spearman_sd": round(spearman_std, 4),
            "spearman_min": round(spearman_min, 4),
            "spearman_q25": round(spearman_p25, 4),
            "spearman_median": round(spearman_p50, 4),
            "spearman_q75": round(spearman_p75, 4),
        })
    return pd.DataFrame(results)


def write_inter_rater_outputs(run_dir: Path) -> None:
    df_scores, score_cols = load_rating_matrix()

    learning_cols = [c for c in score_cols
                     if any(c.startswith(f"{i}、") for i in range(1, 25))]
    negotiation_cols = [c for c in score_cols
                        if any(c.startswith(f"{i}、") for i in range(26, 31))]

    item_groups = {
        "all_39_items": score_cols,
        "learning_game_24_items": learning_cols,
        "negotiation_game_15_items": negotiation_cols,
    }

    result = compute_all(df_scores, item_groups)
    write_csv(output_path(run_dir, "human", "inter_rater_agreement.csv"), result)
    print(result.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="inter-rater-20260528")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)
    write_inter_rater_outputs(run_dir)
    print(f"\nOutput written to: {output_path(run_dir, 'human', 'inter_rater_agreement.csv')}")


if __name__ == "__main__":
    main()
