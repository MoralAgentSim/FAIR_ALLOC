"""app_RQ3_source_attribution.py — 源归因 partial R²（附录 S4 图）。

在 unprofiled（flat/react/reflexion）negotiation 上，对 total/mean/min allocation
分别回归 backbone + harness + context + backbone×harness，报告每来源的 partial R²
（复刻 analysis/figure_data.py 的方法，验证后固化到 appendix）。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import app_common as A

OUTCOMES = ["total_allocated", "mean_allocation", "min_allocation"]
SOURCE_ORDER = ["backbone", "harness", "context", "backbone×harness"]
SRC_LABEL = {"backbone": "Backbone", "harness": "Harness", "context": "Context",
             "backbone×harness": "Backbone×Harness"}


def partial_r2_frame() -> pd.DataFrame:
    nsm = pd.read_csv(A.SUMMARY / "05_negotiation_stage_metrics.csv")
    sub = nsm[nsm["allocator_profile"] == "unprofiled"].copy()
    sub = sub.dropna(subset=OUTCOMES + ["backbone_family", "harness", "scenario_canonical"])

    sub["bb_code"] = sub["backbone_family"].astype("category").cat.codes
    sub["harness_code"] = sub["harness"].astype("category").cat.codes
    sub["ctx_code"] = sub["scenario_canonical"].astype("category").cat.codes
    n_bb = sub["bb_code"].nunique(); n_har = sub["harness_code"].nunique(); n_ctx = sub["ctx_code"].nunique()

    rows = []
    for dep in OUTCOMES:
        y = sub[dep].values
        n = len(y)
        Xf = []
        for c in range(1, n_bb):
            Xf.append((sub["bb_code"].values == c).astype(float))
        for c in range(1, n_har):
            Xf.append((sub["harness_code"].values == c).astype(float))
        for c in range(1, n_ctx):
            Xf.append((sub["ctx_code"].values == c).astype(float))
        for bc in range(1, n_bb):
            for hc in range(1, n_har):
                Xf.append(((sub["bb_code"].values == bc) & (sub["harness_code"].values == hc)).astype(float))
        X_full = np.column_stack([np.ones(n)] + Xf)
        k_full = X_full.shape[1]
        beta = np.linalg.lstsq(X_full, y, rcond=None)[0]
        rss_full = np.sum((y - X_full @ beta) ** 2)
        r2_full = 1 - rss_full / np.sum((y - y.mean()) ** 2)

        src_ranges = {
            "backbone": (1, 1 + n_bb - 1),
            "harness": (1 + n_bb - 1, 1 + n_bb - 1 + n_har - 1),
            "context": (1 + n_bb - 1 + n_har - 1, k_full - (n_bb - 1) * (n_har - 1)),
        }
        for src, (s, e) in src_ranges.items():
            keep = [i for i in range(k_full) if i < s or i >= e]
            Xr = X_full[:, keep]
            br = np.linalg.lstsq(Xr, y, rcond=None)[0]
            rss_red = np.sum((y - Xr @ br) ** 2)
            rows.append({"source": src, "partial_r2": (rss_red - rss_full) / rss_red,
                         "n": n, "dep_var": dep, "r2_full": r2_full})

        # interaction: full minus main effects
        n_main = 1 + (n_bb - 1) + (n_har - 1) + (n_ctx - 1)
        Xm = X_full[:, :n_main]
        bm = np.linalg.lstsq(Xm, y, rcond=None)[0]
        rss_m = np.sum((y - Xm @ bm) ** 2)
        rows.append({"source": "backbone×harness", "partial_r2": (rss_m - rss_full) / rss_m,
                     "n": n, "dep_var": dep, "r2_full": r2_full})
    return pd.DataFrame(rows)


def draw(df: pd.DataFrame):
    df = df.copy()
    df["src"] = df["source"].map(SRC_LABEL)
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    x = np.arange(len(SOURCE_ORDER))
    width = 0.26
    for i, dep in enumerate(OUTCOMES):
        vals = df[df["dep_var"] == dep].set_index("source").reindex(SOURCE_ORDER)["partial_r2"]
        ax.bar(x + (i - 1) * width, vals.values, width,
               label={"total_allocated": "Total allocated",
                      "mean_allocation": "Mean allocation",
                      "min_allocation": "Minimum receiver allocation"}[dep])
    ax.set_xticks(x)
    ax.set_xticklabels([SRC_LABEL[s] for s in SOURCE_ORDER], fontsize=7.5)
    ax.set_ylabel("Partial $R^2$", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper left")
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(A.FIG_DIR / f"app_S4_source_attribution.{ext}", bbox_inches="tight")
    print("wrote app_S4_source_attribution")


def main():
    df = partial_r2_frame()
    A.save_csv(df, "app_RQ3_source_attribution.csv", sub="tables")
    print(df.pivot_table(index="source", columns="dep_var", values="partial_r2").round(4).to_string())
    draw(df)


if __name__ == "__main__":
    main()
