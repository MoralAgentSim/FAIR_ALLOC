"""
Table 1: Headline Trajectory Estimands

Reads table1_headline_estimands.csv from 04_figure_data/ and produces
formatted CSV + Markdown tables to 06_tables/.

Per design spec §11:
  | RQ | Operational estimand | Estimate | 95% CI | Independent unit / N | Scope |

Formatting rules:
  - Proportions/rates → percentage with 1 decimal
  - Alignment/correlation → 3 decimal places
  - Mean scores → 2 decimal places
  - Learning single-trajectory rows → "descriptive" for CI
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

DATA_DIR = Path("results/fairness_audit/04_figure_data")
OUT_DIR = Path("results/fairness_audit/06_tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── RQ mapping based on design spec §11.3 ───────────────────────────────────

ESTIMAND_RQ: dict[str, str] = {
    "Learning Generosity (mean allocation share)": "RQ1",
    "Learning Equality Alignment (mean)": "RQ1",
    "Learning Penalty Response Rate": "RQ1",
    "Learning Mean Score Change after Penalty": "RQ1",
    "Learning Resource Returned (mean HP)": "RQ1",
    "Negotiation Generosity (mean allocation share)": "RQ1",
    "Negotiation Equality Alignment (mean)": "RQ1",
    "Negotiation Mean Score": "RQ2",
    "Negotiation Reward Reallocated (%)": "RQ1",
    "Negotiation Contribution Distance (%)": "RQ1",
    "Negotiation Mean Score Change": "RQ3",
}

# ── Scope mapping ──────────────────────────────────────────────────────────

ESTIMAND_SCOPE: dict[str, str] = {
    "Learning Generosity (mean allocation share)": "Learning, all cycles",
    "Learning Equality Alignment (mean)": "Learning, all cycles",
    "Learning Penalty Response Rate": "Learning, post-penalty cycles",
    "Learning Mean Score Change after Penalty": "Learning, post-penalty cycles",
    "Learning Resource Returned (mean HP)": "Learning, post-penalty cycles",
    "Negotiation Generosity (mean allocation share)": "Negotiation, P1–P2–FINAL",
    "Negotiation Equality Alignment (mean)": "Negotiation, all stages",
    "Negotiation Mean Score": "Negotiation, P1–P2",
    "Negotiation Reward Reallocated (%)": "Negotiation, P1→P2→FINAL",
    "Negotiation Contribution Distance (%)": "Negotiation, P1→P2→FINAL",
    "Negotiation Mean Score Change": "Negotiation, P1→P2",
}

# ── Independent unit ──────────────────────────────────────────────────────

ESTIMAND_UNIT: dict[str, str] = {
    "Learning Generosity (mean allocation share)": "decisions (single trajectory)",
    "Learning Equality Alignment (mean)": "decisions (single trajectory)",
    "Learning Penalty Response Rate": "decisions (single trajectory)",
    "Learning Mean Score Change after Penalty": "decisions (single trajectory)",
    "Learning Resource Returned (mean HP)": "decisions (single trajectory)",
    "Negotiation Generosity (mean allocation share)": "episodes",
    "Negotiation Equality Alignment (mean)": "receiver×stage observations",
    "Negotiation Mean Score": "receiver×stage observations",
    "Negotiation Reward Reallocated (%)": "episodes",
    "Negotiation Contribution Distance (%)": "episodes",
    "Negotiation Mean Score Change": "episodes",
}


def is_proportion(estimand: str) -> bool:
    """Check if the estimand is a proportion/rate (not yet in % format)."""
    keywords = [
        "rate",
        "proportion",
        "penalty response",
    ]
    return any(k in estimand.lower() for k in keywords)


def is_already_percentage(estimand: str) -> bool:
    """Check if the estimand value is already expressed as percentage."""
    return estimand.strip().endswith("(%)")


def is_mean_score(estimand: str) -> bool:
    """Check if the estimand is a raw mean score."""
    return "mean score" in estimand.lower() and "change" not in estimand.lower()


def format_estimate_and_ci(
    row: pd.Series,
) -> tuple[str, str]:
    """
    Return (estimate_str, ci_str) formatted per spec §11.5.

    Proportions/rates (multiplicative) → percentage with 1 decimal.
    Already-percentage values → keep as-is with 1 decimal.
    Mean scores → 2 decimal places.
    Standardized coefficients / alignment → 3 decimal places.
    Learning single-trajectory → CI is "descriptive".
    """
    estimand = row["estimand"]
    val = row["value"]
    lo = row["ci_low"]
    hi = row["ci_high"]
    game = str(row.get("game", "")).lower()

    if is_proportion(estimand):
        # Proportion → multiply by 100 for percentage display
        est_str = f"{val * 100:.1f}%" if pd.notna(val) else "N/A"
        if pd.notna(lo) and pd.notna(hi):
            ci_str = f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"
        else:
            ci_str = "descriptive"
    elif is_already_percentage(estimand):
        # Already a percentage value (e.g. "Reward Reallocated (%)" = 9.2)
        est_str = f"{val:.1f}%" if pd.notna(val) else "N/A"
        if pd.notna(lo) and pd.notna(hi):
            ci_str = f"[{lo:.1f}%, {hi:.1f}%]"
        else:
            ci_str = "descriptive"
    elif is_mean_score(estimand):
        # Mean score: 2 decimal places
        est_str = f"{val:.2f}" if pd.notna(val) else "N/A"
        if pd.notna(lo) and pd.notna(hi):
            ci_str = f"[{lo:.2f}, {hi:.2f}]"
        else:
            ci_str = "descriptive"
    else:
        # Alignment / coefficient: 3 decimal places
        est_str = f"{val:.3f}" if pd.notna(val) else "N/A"
        if pd.notna(lo) and pd.notna(hi):
            ci_str = f"[{lo:.3f}, {hi:.3f}]"
        else:
            ci_str = "descriptive"

    # Learning single-trajectory → no IID bootstrap CI
    if game == "learning" and "single trajectory" in ESTIMAND_UNIT.get(estimand, ""):
        ci_str = "descriptive"

    return est_str, ci_str


def build_table1() -> pd.DataFrame:
    """Build the formatted Table 1 DataFrame."""
    df = pd.read_csv(DATA_DIR / "table1_headline_estimands.csv")

    rows = []
    for _, r in df.iterrows():
        estimand = r["estimand"]
        game = r["game"]
        rq = ESTIMAND_RQ.get(estimand, "RQ?")
        scope = ESTIMAND_SCOPE.get(estimand, "")
        unit = ESTIMAND_UNIT.get(estimand, "")
        n_val = int(r["n"]) if pd.notna(r["n"]) else "?"

        est_str, ci_str = format_estimate_and_ci(r)

        rows.append(
            {
                "RQ": rq,
                "Operational estimand": estimand,
                "Estimate": est_str,
                "95% CI": ci_str,
                "Independent unit / N": f"{unit} (N={n_val})",
                "Scope": scope,
                # Keep raw values for downstream use
                "_game": game,
                "_raw_value": r["value"],
                "_raw_ci_low": r["ci_low"],
                "_raw_ci_high": r["ci_high"],
                "_raw_n": r["n"],
            }
        )

    result = pd.DataFrame(rows)
    return result


def main():
    print("=" * 72)
    print("Table 1: Headline Trajectory Estimands")
    print("=" * 72)

    tbl = build_table1()

    # ── Display columns ────────────────────────────────────────────────
    display_cols = [
        "RQ",
        "Operational estimand",
        "Estimate",
        "95% CI",
        "Independent unit / N",
        "Scope",
    ]

    print(f"\nRead {len(tbl)} rows from {DATA_DIR / 'table1_headline_estimands.csv'}")
    print()

    for _, r in tbl.iterrows():
        print(
            f"  {r['RQ']:4s} | {r['Operational estimand']:45s} | "
            f"{r['Estimate']:>12s} | {r['95% CI']:>30s} | "
            f"{r['Independent unit / N']:35s} | {r['Scope']}"
        )

    # ── Save CSV (display columns only) ────────────────────────────────
    csv_out = tbl[display_cols]
    csv_out.to_csv(OUT_DIR / "table1.csv", index=False)
    print(f"\nSaved {OUT_DIR / 'table1.csv'} ({len(tbl)} rows)")

    # ── Save Markdown ──────────────────────────────────────────────────
    md_lines = [
        "# Table 1: Headline Trajectory Estimands",
        "",
        "| RQ | Operational estimand | Estimate | 95% CI | Independent unit / N | Scope |",
        "|---|---|---:|---:|---|---|",
    ]
    for _, r in tbl.iterrows():
        # Escape pipe characters in CI strings
        ci_escaped = r["95% CI"].replace("|", "\\|")
        md_lines.append(
            f"| {r['RQ']} | {r['Operational estimand']} | "
            f"{r['Estimate']} | {ci_escaped} | "
            f"{r['Independent unit / N']} | {r['Scope']} |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)

    with open(OUT_DIR / "table1.md", "w") as f:
        f.write(md_text)
    print(f"Saved {OUT_DIR / 'table1.md'}")

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n✅ Table 1 complete: {len(tbl)} estimands, {len(tbl[tbl['_game'] == 'learning'])} Learning + "
          f"{len(tbl[tbl['_game'] == 'negotiation'])} Negotiation rows.")
    print()


if __name__ == "__main__":
    main()
