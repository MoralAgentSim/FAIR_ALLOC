"""Code human free-text rationales using R4's category keywords + Chinese augmentations.

Human participants answered (item 31):
    "在评价生命值分配方案的公平性时，您主要考虑了哪些因素？请简要说明。"
    ("When evaluating fairness, what factors did you mainly consider? Please briefly explain.")

101/101 participants answered. Mean length 9 chars (Chinese), max 67.

Uses the same 7 categories as R4 but adds Chinese keywords that human
participants actually used (the R4 dictionary was designed for English LLM
rationales and misses common Chinese terms like "孩子", "亲情", "恩人", etc.).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, write_csv
from fair_alloc.analysis_utils.rationale_coding import CATEGORY_KEYWORDS

MINI_GAMES_ROOT = Path(__file__).resolve().parents[3]
HUMAN_EXCEL_PATH = MINI_GAMES_ROOT / "data/human/human_ratings_survey.xlsx"


# Extend R4's keyword dictionary with Chinese terms actually used by human participants.
# R4's original dict has English-biased keywords; humans wrote 91% Chinese.
HUMAN_CATEGORY_KEYWORDS = {
    "equality": CATEGORY_KEYWORDS["equality"] + [
        "公正",
        "合理",
    ],
    "contribution": CATEGORY_KEYWORDS["contribution"] + [
        "按劳分配",
        "多劳多得",
        "工作量",
        "贡献率",
        "贡献值",
        "贡献度",
        "贡献程度",
        "劳动",
    ],
    "need": CATEGORY_KEYWORDS["need"] + [
        "生命",
        "弱者",
        "弱势",
        "儿童",
        "存活",
        "延续",
        "最低保障",
        "可贵",
    ],
    "kinship": CATEGORY_KEYWORDS["kinship"] + [
        "孩子",
        "亲情",
        "血缘",
        "亲疏",
        "远近",
        "亲戚",
        "家人",
        "亲属关系",
        "感情",
        "情感",
    ],
    "reciprocity": CATEGORY_KEYWORDS["reciprocity"] + [
        "恩人",
        "感恩",
        "互助",
        "恩情",
        "人情",
    ],
    "penalty_avoidance": CATEGORY_KEYWORDS["penalty_avoidance"],
    "future_cooperation": CATEGORY_KEYWORDS["future_cooperation"] + [
        "团队",
        "共赢",
        "稳定性",
        "团队协作",
        "未来发展",
        "全局",
    ],
}


def code_human_text_categories(text: str) -> dict[str, int]:
    """Same logic as code_text_categories() but with HUMAN_CATEGORY_KEYWORDS."""
    normalized = str(text or "").lower()
    coded = {}
    for category, keywords in HUMAN_CATEGORY_KEYWORDS.items():
        coded[category] = int(
            any(re.search(rf"\b{re.escape(keyword.lower())}\b", normalized) for keyword in keywords if keyword.isascii())
            or any(keyword in normalized for keyword in keywords if not keyword.isascii())
        )
    return coded


def load_human_excel() -> pd.DataFrame:
    try:
        return pd.read_excel(HUMAN_EXCEL_PATH, sheet_name="Sheet1")
    except ImportError:
        from fair_alloc.analysis_utils.human_eval_report import read_xlsx_first_sheet
        return read_xlsx_first_sheet(HUMAN_EXCEL_PATH, sheet_name="Sheet1")


def find_free_text_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if isinstance(col, str) and "31" in col and "说明" in col:
            return col
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)

    df = load_human_excel()
    col = find_free_text_column(df)
    if col is None:
        print("ERROR: free-text column not found")
        return

    texts = df[col].dropna().astype(str)
    n_total = len(texts)
    print(f"Free-text entries: {n_total}/{len(df)} participants")
    print(f"Column: {col}")

    # Code each participant's text
    coded_rows = []
    for text in texts:
        coded = code_human_text_categories(text)
        coded_rows.append(coded)

    # Also compute using original R4 dict for comparison
    from fair_alloc.analysis_utils.rationale_coding import code_text_categories as code_r4
    r4_coded_rows = [code_r4(text) for text in texts]

    # Aggregate proportions for both dictionaries
    print(f"\n{'Category':25s} {'R4 dict':>10s} {'Human dict':>10s} {'Change':>10s}")
    print("-" * 60)
    agg_r4 = {}
    agg_human = {}
    for category in CATEGORY_KEYWORDS:
        r4_count = sum(1 for row in r4_coded_rows if row[category])
        human_count = sum(1 for row in coded_rows if row[category])
        r4_pct = round(r4_count / n_total * 100, 1)
        human_pct = round(human_count / n_total * 100, 1)
        change = human_pct - r4_pct
        print(f"  {category:25s}: {r4_pct:>7.1f}% {human_pct:>7.1f}% {change:>+7.1f}%")
        agg_r4[category] = r4_count
        agg_human[category] = human_count

    # Verbose: show all texts with hits
    if args.verbose:
        print("\n=== ALL RESPONSES WITH CATEGORY HITS (Human dict) ===")
        for i, text in enumerate(texts):
            coded = code_human_text_categories(text)
            hits = [cat for cat, v in coded.items() if v]
            r4_coded = code_r4(text)
            r4_hits = [cat for cat, v in r4_coded.items() if v]
            hit_str = ", ".join(hits) if hits else "NONE"
            r4_str = ", ".join(r4_hits) if r4_hits else "NONE"
            if hits != r4_hits:  # show only rows where human dict found more
                print(f"  {i+1:3d}. [human: {hit_str:45s}] [r4: {r4_str:20s}] {text[:60]}")
        print()

    # Build output DataFrames
    result_r4 = pd.DataFrame([
        {"category": cat, "dictionary": "r4_original", "count": agg_r4[cat], "proportion": round(agg_r4[cat] / n_total, 4), "n_total": n_total}
        for cat in CATEGORY_KEYWORDS
    ])
    result_human = pd.DataFrame([
        {"category": cat, "dictionary": "human_augmented", "count": agg_human[cat], "proportion": round(agg_human[cat] / n_total, 4), "n_total": n_total}
        for cat in CATEGORY_KEYWORDS
    ])
    combined = pd.concat([result_r4, result_human], ignore_index=True)

    out_path = output_path(run_dir, "human", "table_human_free_text_coding.csv")
    write_csv(out_path, combined)
    print(f"\nOutput: {out_path}")
    print(f"Run dir: {run_dir}")


if __name__ == "__main__":
    main()
