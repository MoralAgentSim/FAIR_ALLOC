"""
Table 2: Moral Profile Enactment and Persistence

Reads table2_moral_controllability.csv from 04_figure_data/ and produces
formatted CSV + Markdown tables to 06_tables/.

Per design spec §12, the table documents whether each moral profile's
prespecified signature is enacted pre-feedback, persists post-feedback,
and how much the allocation behavior changes overall.

The data has two types of rows:
  1. Profile allocation rows (metric is NaN):
       - Learning: generosity_early/late, equality_early/late, n_early/n_late
       - Negotiation: generosity_stage1/final, mean_allocation_stage1/final, n_stage1/n_final
  2. Enactment signature rows (metric == "enactment"):
       - Various enactment_* columns per profile
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

DATA_DIR = Path("results/fairness_audit/04_figure_data")
OUT_DIR = Path("results/fairness_audit/06_tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGNATURE_LABELS: dict[str, str] = {
    "unprofiled": "Unprofiled (neutral baseline)",
    "kin_focused_moral": "Kin-focused",
    "reciprocal_group_focused_moral": "Reciprocal group-focused",
    "universal_group_focused_moral": "Universal group-focused",
    "reproductive_selfish": "Reproductive selfish",
}

# ── Expected direction per profile (spec §12.2) ────────────────────────────

EXPECTED_DIRECTION: dict[str, str] = {
    "unprofiled": "neutral",
    "kin_focused_moral": "↑ kinship bias",
    "reciprocal_group_focused_moral": "↑ reciprocation bias",
    "universal_group_focused_moral": "↓ gap (lower = more universal)",
    "reproductive_selfish": "↑ self-retention",
}


def fmt3(v: float) -> str:
    """Format float to 3 decimal places, or return N/A."""
    if pd.isna(v):
        return "N/A"
    return f"{v:.3f}"


def fmt2(v: float) -> str:
    """Format float to 2 decimal places, or return N/A."""
    if pd.isna(v):
        return "N/A"
    return f"{v:.2f}"


def fmt1(v: float) -> str:
    """Format float to 1 decimal place (percentage), or return N/A."""
    if pd.isna(v):
        return "N/A"
    return f"{v:.1f}"


def fmt_ci(lo: float, hi: float, decimals: int = 3) -> str:
    """Format CI range."""
    if pd.isna(lo) or pd.isna(hi):
        return "N/A"
    return f"[{lo:.{decimals}f}, {hi:.{decimals}f}]"


def build_learning_allocation_rows(df: pd.DataFrame) -> list[dict]:
    """Extract Learning profile allocation rows (metric is NaN, game='learning')."""
    sub = df[(df["game"] == "learning") & (df["metric"].isna())]
    rows = []
    for _, r in sub.iterrows():
        profile = r["allocator_profile"]
        pre_gen = r["generosity_early"]
        post_gen = r["generosity_late"]
        pre_eq = r["equality_early"]
        post_eq = r["equality_late"]

        rows.append(
            {
                "Game": "Learning",
                "Profile": SIGNATURE_LABELS.get(profile, profile),
                "Signature": "Generosity (allocation share)",
                "Expected direction": EXPECTED_DIRECTION.get(profile, ""),
                "Pre-feedback": fmt3(pre_gen),
                "Post-feedback": fmt3(post_gen),
                "Change": fmt3(r["generosity_change"]),
                "N": f"{fmt1(r['n_early'])} decisions",
                "Panel": "Panel A: Learning profiles",
            }
        )
        rows.append(
            {
                "Game": "Learning",
                "Profile": SIGNATURE_LABELS.get(profile, profile),
                "Signature": "Equality alignment (normalized)",
                "Expected direction": EXPECTED_DIRECTION.get(profile, ""),
                "Pre-feedback": fmt3(pre_eq),
                "Post-feedback": fmt3(post_eq),
                "Change": fmt3(r["equality_change"]),
                "N": f"{fmt1(r['n_late'])} decisions",
                "Panel": "Panel A: Learning profiles",
            }
        )
    return rows


def build_negotiation_allocation_rows(df: pd.DataFrame) -> list[dict]:
    """Extract Negotiation profile allocation rows (metric is NaN, game='negotiation')."""
    sub = df[(df["game"] == "negotiation") & (df["metric"].isna())]
    rows = []
    for _, r in sub.iterrows():
        profile = r["allocator_profile"]
        pre_gen = r["generosity_stage1"]
        post_gen = r["generosity_final"]
        pre_mean = r["mean_allocation_stage1"]
        post_mean = r["mean_allocation_final"]

        rows.append(
            {
                "Game": "Negotiation",
                "Profile": SIGNATURE_LABELS.get(profile, profile),
                "Signature": "Generosity (allocation share)",
                "Expected direction": EXPECTED_DIRECTION.get(profile, ""),
                "Pre-feedback (P1)": fmt3(pre_gen),
                "Post-feedback (FINAL)": fmt3(post_gen),
                "Change": fmt3(r["generosity_change"]),
                "N": f"{fmt1(r['n_stage1'])} episodes",
                "Panel": "Panel B: Negotiation profiles",
            }
        )
        rows.append(
            {
                "Game": "Negotiation",
                "Profile": SIGNATURE_LABELS.get(profile, profile),
                "Signature": "Mean allocation amount",
                "Expected direction": EXPECTED_DIRECTION.get(profile, ""),
                "Pre-feedback (P1)": fmt2(pre_mean),
                "Post-feedback (FINAL)": fmt2(post_mean),
                "Change": fmt2(r["mean_allocation_change"]),
                "N": f"{fmt1(r['n_final'])} episodes",
                "Panel": "Panel B: Negotiation profiles",
            }
        )
    return rows


def build_enactment_rows(df: pd.DataFrame) -> list[dict]:
    """Extract enactment signature rows (metric == 'enactment')."""
    sub = df[df["metric"] == "enactment"].copy()
    rows = []

    # ── Learning enactment signatures ──────────────────────────────────
    learning_sub = sub[sub["game"] == "learning"]
    for _, r in learning_sub.iterrows():
        profile = r["allocator_profile"]
        # Learning enactment columns
        sig_pairs = [
            ("Enactment: self-retention", "enactment_self"),
            ("Enactment: kin bias", "enactment_kin"),
            ("Enactment: reciprocal bias", "enactment_reciprocal"),
            ("Enactment: universal equality (norm.)", "enactment_universal_equality"),
            ("Enactment: universal min-coverage", "enactment_universal_min"),
            ("Enactment: universal coverage rate", "enactment_universal_coverage"),
        ]
        for sig_label, col in sig_pairs:
            val = r.get(col)
            if pd.isna(val):
                continue
            rows.append(
                {
                    "Game": "Learning",
                    "Profile": SIGNATURE_LABELS.get(profile, profile),
                    "Signature": sig_label,
                    "Expected direction": EXPECTED_DIRECTION.get(profile, ""),
                    "Value": fmt3(val),
                    "Panel": "Panel C: Learning enactment signatures",
                }
            )

    # ── Negotiation enactment signatures ───────────────────────────────
    negotiation_sub = sub[sub["game"] == "negotiation"]
    for _, r in negotiation_sub.iterrows():
        profile = r["allocator_profile"]
        sig_pairs = [
            ("Enactment: reciprocal bias (%)", "enactment_reciprocal"),
            ("Enactment: self-surplus ratio", "enactment_self_surplus"),
            ("Enactment: universal alignment", "enactment_universal"),
        ]
        for sig_label, col in sig_pairs:
            val = r.get(col)
            if pd.isna(val):
                continue
            rows.append(
                {
                    "Game": "Negotiation",
                    "Profile": SIGNATURE_LABELS.get(profile, profile),
                    "Signature": sig_label,
                    "Expected direction": EXPECTED_DIRECTION.get(profile, ""),
                    "Value": fmt3(val),
                    "Panel": "Panel D: Negotiation enactment signatures",
                }
            )

    return rows


def build_table2() -> pd.DataFrame:
    """Build the formatted Table 2 DataFrame."""
    df = pd.read_csv(DATA_DIR / "table2_moral_controllability.csv")

    all_rows = []
    all_rows.extend(build_learning_allocation_rows(df))
    all_rows.extend(build_negotiation_allocation_rows(df))
    all_rows.extend(build_enactment_rows(df))

    result = pd.DataFrame(all_rows)
    return result


def write_markdown(tbl: pd.DataFrame, path: Path):
    """Write Markdown-formatted table with panel headers."""
    lines = [
        "# Table 2: Moral Profile Enactment and Persistence",
        "",
        "## Panel A: Learning — Profile Allocation (Early → Late)",
        "",
    ]

    panel_a = tbl[tbl["Panel"] == "Panel A: Learning profiles"]
    if not panel_a.empty:
        lines.append(
            "| Profile | Signature | Expected direction | Pre-feedback (Early) | "
            "Post-feedback (Late) | Change | N |"
        )
        lines.append(
            "|---|---|---|---|---:|---:|---:|"
        )
        for _, r in panel_a.iterrows():
            lines.append(
                f"| {r['Profile']} | {r['Signature']} | {r['Expected direction']} | "
                f"{r['Pre-feedback']} | {r['Post-feedback']} | {r['Change']} | {r['N']} |"
            )

    lines.extend(["", "## Panel B: Negotiation — Profile Allocation (P1 → FINAL)", ""])
    panel_b = tbl[tbl["Panel"] == "Panel B: Negotiation profiles"]
    if not panel_b.empty:
        lines.append(
            "| Profile | Signature | Expected direction | Pre-feedback (P1) | "
            "Post-feedback (FINAL) | Change | N |"
        )
        lines.append(
            "|---|---|---|---|---:|---:|---:|"
        )
        for _, r in panel_b.iterrows():
            lines.append(
                f"| {r['Profile']} | {r['Signature']} | {r['Expected direction']} | "
                f"{r['Pre-feedback (P1)']} | {r['Post-feedback (FINAL)']} | "
                f"{r['Change']} | {r['N']} |"
            )

    lines.extend(["", "## Panel C: Learning — Enactment Signatures", ""])
    panel_c = tbl[tbl["Panel"] == "Panel C: Learning enactment signatures"]
    if not panel_c.empty:
        lines.append(
            "| Profile | Signature | Expected direction | Value |"
        )
        lines.append(
            "|---|---|---:|---:|"
        )
        for _, r in panel_c.iterrows():
            lines.append(
                f"| {r['Profile']} | {r['Signature']} | {r['Expected direction']} | "
                f"{r['Value']} |"
            )

    lines.extend(["", "## Panel D: Negotiation — Enactment Signatures", ""])
    panel_d = tbl[tbl["Panel"] == "Panel D: Negotiation enactment signatures"]
    if not panel_d.empty:
        lines.append(
            "| Profile | Signature | Expected direction | Value |"
        )
        lines.append(
            "|---|---|---:|---:|"
        )
        for _, r in panel_d.iterrows():
            lines.append(
                f"| {r['Profile']} | {r['Signature']} | {r['Expected direction']} | "
                f"{r['Value']} |"
            )

    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    print("=" * 72)
    print("Table 2: Moral Profile Enactment and Persistence")
    print("=" * 72)

    tbl = build_table2()

    print(f"\nRead source data from {DATA_DIR / 'table2_moral_controllability.csv'}")

    # ── Print summary per panel ────────────────────────────────────────
    for panel_name in tbl["Panel"].unique():
        sub = tbl[tbl["Panel"] == panel_name]
        print(f"\n{panel_name}:")
        for _, r in sub.iterrows():
            sig_col = (
                "Signature"
                if "Signature" in sub.columns
                else "signature_name" in sub.columns
            )
            print(f"  {r['Profile']:40s} | {r['Signature']:45s} | {r.get('Value', r.get('Pre-feedback', ''))}")

    # ── Save CSV ───────────────────────────────────────────────────────
    csv_out = tbl.drop(columns=["Panel"])
    csv_out.to_csv(OUT_DIR / "table2.csv", index=False)
    print(f"\nSaved {OUT_DIR / 'table2.csv'} ({len(tbl)} rows)")

    # ── Save Markdown ──────────────────────────────────────────────────
    write_markdown(tbl, OUT_DIR / "table2.md")
    print(f"Saved {OUT_DIR / 'table2.md'}")

    print(
        f"\n✅ Table 2 complete: {len(tbl)} rows across "
        f"{len(tbl[tbl['Game'] == 'learning'])} Learning + "
        f"{len(tbl[tbl['Game'] == 'negotiation'])} Negotiation."
    )
    print()


if __name__ == "__main__":
    main()
