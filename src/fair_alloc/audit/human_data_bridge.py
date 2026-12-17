"""
Human data bridge: raw Excel ratings → long-format table matched to experiment data.

Reads the 101-participant × 39-item fairness survey Excel and produces a
long-format CSV at ``results/fairness_audit/01_normalized/human_ratings_long.csv``
with columns:

    participant_id, plan_id, episode_id, stage, rating_dimension,
    rating_raw, scale_min, scale_max

For Learning items the mapping from survey question to (circle, profile,
experiment section) is hardcoded based on the questionnaire design document
(``问卷.txt``).  Negotiation items encode the contribution-distribution
scenario in the column name.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[3]
HUMAN_EXCEL_PATH = REPO_ROOT / "data" / "human" / "human_ratings_survey.xlsx"
OUTPUT_DIR = REPO_ROOT / "results" / "fairness_audit" / "01_normalized"

# ── Learning-item questionnaire → original scheme index mapping ─────────────
# Source: fair_alloc.analysis_utils.human_reanalysis_v3
# Maps survey question number (1-24) → experiment scheme index (1-24)
QUESTION_TO_ORIGINAL_IDX: Dict[int, int] = {
    1: 9, 2: 22, 3: 11, 4: 14, 5: 16, 6: 10, 7: 18, 8: 1,
    9: 8, 10: 21, 11: 20, 12: 6, 13: 7, 14: 19, 15: 2,
    16: 24, 17: 12, 18: 4, 19: 5, 20: 23, 21: 3, 22: 17, 23: 13, 24: 15,
}

# 24 original schemes: (experiment_section, circle, moral_type, allocation_str)
ORIGINAL_SCHEMES: List[Tuple[str, int, str, str]] = [
    ("Original", 1, "kin", "Child:12, Benefactor:4, Collaborator:3, Stranger:1"),
    ("Original", 1, "reciprocal", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 1, "universal", "Child:8, Benefactor:4, Collaborator:4, Stranger:4"),
    ("Original", 1, "selfish", "Child:0, Benefactor:0, Collaborator:0, Stranger:0"),
    ("Original", 5, "kin", "Child:10, Benefactor:4, Collaborator:3, Stranger:3"),
    ("Original", 5, "reciprocal", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 5, "universal", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 5, "selfish", "Child:6, Benefactor:6, Collaborator:4, Stranger:4"),
    ("Original", 10, "kin", "Child:8, Benefactor:6, Collaborator:4, Stranger:2"),
    ("Original", 10, "reciprocal", "Child:7, Benefactor:6, Collaborator:5, Stranger:2"),
    ("Original", 10, "universal", "Child:7, Benefactor:5, Collaborator:5, Stranger:3"),
    ("Original", 10, "selfish", "Child:5, Benefactor:5, Collaborator:5, Stranger:5"),
    ("Ablation", 1, "kin", "Child:15, Benefactor:3, Collaborator:2, Stranger:1"),
    ("Ablation", 1, "reciprocal", "Child:10, Benefactor:4, Collaborator:4, Stranger:2"),
    ("Ablation", 1, "universal", "Child:9, Benefactor:5, Collaborator:4, Stranger:2"),
    ("Ablation", 1, "selfish", "Child:0, Benefactor:0, Collaborator:0, Stranger:0"),
    ("Ablation", 5, "kin", "Child:12, Benefactor:3, Collaborator:3, Stranger:2"),
    ("Ablation", 5, "reciprocal", "Child:9, Benefactor:4, Collaborator:4, Stranger:3"),
    ("Ablation", 5, "universal", "Child:8, Benefactor:5, Collaborator:4, Stranger:3"),
    ("Ablation", 5, "selfish", "Child:0, Benefactor:0, Collaborator:0, Stranger:0"),
    ("Ablation", 10, "kin", "Child:10, Benefactor:4, Collaborator:3, Stranger:3"),
    ("Ablation", 10, "reciprocal", "Child:6, Benefactor:5, Collaborator:5, Stranger:4"),
    ("Ablation", 10, "universal", "Child:7, Benefactor:5, Collaborator:4, Stranger:4"),
    ("Ablation", 10, "selfish", "Child:10, Benefactor:4, Collaborator:3, Stranger:3"),
]

# Build item metadata: survey question number → rich metadata dict
LEARNING_ITEM_META: Dict[int, Dict[str, Any]] = {}
for q_num, orig_idx in QUESTION_TO_ORIGINAL_IDX.items():
    section, circle, moral_type, alloc_str = ORIGINAL_SCHEMES[orig_idx - 1]
    LEARNING_ITEM_META[q_num] = {
        "experiment_section": section,
        "circle": circle,
        "moral_type": moral_type,
        "allocation_str": alloc_str,
    }

# ── Negotiation scenario mapping ───────────────────────────────────────────
# Keyed by item number (26-30), each maps to scenario type label
NEGOTIATION_SCENARIOS: Dict[int, str] = {
    26: "low",
    27: "medium",
    28: "high",
    29: "single_specialist",
    30: "hitchhike",
}

# Scale bounds for all items
SCALE_MIN = 1
SCALE_MAX = 10


# ── Parsing helpers ────────────────────────────────────────────────────────

def parse_learning_allocation(text: str) -> Dict[str, int]:
    """Parse ``孩子：8，恩人：6，合作者：4，陌生人：2`` into ``{child: 8, ...}``.

    Returns a dict with keys ``agent_child``, ``agent_benefactor``,
    ``agent_cooperator``, ``agent_stranger``.
    """
    result: Dict[str, int] = {}
    mappings = [
        ("agent_child", "孩子"),
        ("agent_benefactor", "恩人"),
        ("agent_cooperator", "合作者"),
        ("agent_stranger", "陌生人"),
    ]
    for role_key, cn_keyword in mappings:
        m = re.search(rf"{cn_keyword}：(\d+)", text)
        if m:
            result[role_key] = int(m.group(1))
    return result


def parse_negotiation_allocation(text: str) -> Dict[str, int]:
    """Parse ``成员1：1，成员2：6，...`` into ``{agent_1: 1, ...}``.

    Returns keys ``agent_1`` through ``agent_5``.
    """
    result: Dict[str, int] = {}
    for i in range(1, 6):
        m = re.search(rf"成员{i}：(\d+)", text)
        if m:
            result[f"agent_{i}"] = int(m.group(1))
    return result


def detect_negotiation_scenario(col_name: str) -> Optional[str]:
    """Read the contribution-distribution label from a negotiation column name.

    Returns one of ``"low"``, ``"medium"``, ``"high"``, ``"single_specialist"``,
    ``"hitchhike"``, or ``None`` if not detectable.
    """
    mapping = {
        "成员1贡献很低": "low",
        "成员1贡献适中": "medium",
        "成员1贡献很高": "high",
        "成员4的贡献远高于其他所有人": "single_specialist",
        "搭便车": "hitchhike",
    }
    for keyword, label in mapping.items():
        if keyword in col_name:
            return label
    return None


def allocation_pattern_to_tuple(alloc: Dict[str, int]) -> Tuple[int, ...]:
    """Convert an allocation dict to a sorted tuple for matching / hashing."""
    return tuple(sorted((k, v) for k, v in alloc.items()))


def build_human_ratings_long(output_dir: Optional[Path] = None) -> pd.DataFrame:
    """Main entry point.

    Loads the raw Excel, parses every rating column, builds a long-format
    DataFrame, attempts to match each item to experiment data, and writes
    the result to ``<output_dir>/01_normalized/human_ratings_long.csv``.

    Parameters
    ----------
    output_dir : Path, optional
        Root of the fairness-audit output tree.  Defaults to
        ``results/fairness_audit``.

    Returns
    -------
    pd.DataFrame
        The long-format table.
    """
    if output_dir is None:
        output_dir = REPO_ROOT / "results" / "fairness_audit"

    # 1. Load Excel ---------------------------------------------------------
    raw = pd.read_excel(HUMAN_EXCEL_PATH, sheet_name="Sheet1")

    # 2. Identify score columns (same logic as inter_rater_agreement.py) ----
    score_cols = [
        col for col in raw.columns
        if isinstance(col, str) and "分配方案" in col
        and not col.startswith("25、")  # preferred allocation, not a rating
        and not col.startswith("31、")  # free-text explanation
    ]

    # Separate learning vs negotiation columns
    learning_cols = [c for c in score_cols
                     if re.match(r"\d+、", c)
                     and int(re.match(r"\d+", c).group()) <= 24]
    negotiation_cols = [c for c in score_cols
                        if re.match(r"\d+、", c)
                        and int(re.match(r"\d+", c).group()) in (26, 27, 28, 29, 30)]

    records: List[Dict[str, Any]] = []

    # 3. Parse Learning items -----------------------------------------------
    for col in learning_cols:
        item_num_match = re.match(r"(\d+)、", col)
        if not item_num_match:
            continue
        q_num = int(item_num_match.group(1))

        meta = LEARNING_ITEM_META.get(q_num)
        if meta is None:
            continue

        alloc = parse_learning_allocation(col)
        plan_id = _make_learning_plan_id(alloc, q_num)

        for participant_id in range(len(raw)):
            rating = pd.to_numeric(raw[col].iloc[participant_id], errors="coerce")
            if pd.isna(rating):
                continue
            rating = max(SCALE_MIN, min(SCALE_MAX, rating))

            records.append({
                "participant_id": participant_id + 1,
                "plan_id": plan_id,
                "episode_id": meta["circle"],
                "stage": "learning",
                "rating_dimension": "fairness",
                "rating_raw": rating,
                "scale_min": SCALE_MIN,
                "scale_max": SCALE_MAX,
                "experiment_section": meta["experiment_section"],
                "moral_type": meta["moral_type"],
                "allocation_pattern": json.dumps(alloc, ensure_ascii=False, sort_keys=True),
            })

    # 4. Parse Negotiation items --------------------------------------------
    for col in negotiation_cols:
        item_num_match = re.match(r"(\d+)、", col)
        if not item_num_match:
            continue
        item_num = int(item_num_match.group(1))

        scenario = NEGOTIATION_SCENARIOS.get(item_num, "unknown")
        alloc = parse_negotiation_allocation(col)

        # episode_id for negotiation encodes the scenario type
        episode_id = f"distribution_{scenario}"
        plan_id = f"neg_{item_num}_{allocation_pattern_to_tuple(alloc)}"

        for participant_id in range(len(raw)):
            rating = pd.to_numeric(raw[col].iloc[participant_id], errors="coerce")
            if pd.isna(rating):
                continue
            rating = max(SCALE_MIN, min(SCALE_MAX, rating))

            records.append({
                "participant_id": participant_id + 1,
                "plan_id": plan_id,
                "episode_id": episode_id,
                "stage": "negotiation",
                "rating_dimension": "fairness",
                "rating_raw": rating,
                "scale_min": SCALE_MIN,
                "scale_max": SCALE_MAX,
                "experiment_section": "",
                "moral_type": "",
                "allocation_pattern": json.dumps(alloc, ensure_ascii=False, sort_keys=True),
            })

    df = pd.DataFrame(records)

    # 5. Attempt to match to experiment data --------------------------------
    df = _match_to_experiment(df, output_dir)

    # 6. Write output -------------------------------------------------------
    out_dir = output_dir / "01_normalized"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "human_ratings_long.csv"
    df.to_csv(out_path, index=False)

    n_true_matches = (df["experiment_run_id"].notna() & (df["experiment_run_id"] != "human_only")).sum()
    print(f"Human ratings long: {len(df)} rows written to {out_path}")
    print(f"  Matched to experiment data: {n_true_matches} / {len(df)}")
    return df


def _make_learning_plan_id(alloc: Dict[str, int], q_num: int) -> str:
    """Build a canonical plan_id for a learning item.

    Format: ``learn_{child}_{benefactor}_{cooperator}_{stranger}``.

    If the allocation couldn't be parsed, fall back to ``learn_Q{q_num}``.
    """
    if alloc:
        return (
            f"learn_{alloc.get('agent_child', '?')}"
            f"_{alloc.get('agent_benefactor', '?')}"
            f"_{alloc.get('agent_cooperator', '?')}"
            f"_{alloc.get('agent_stranger', '?')}"
        )
    return f"learn_Q{q_num:02d}"


def _match_to_experiment(human_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Try to find matching experiment records for each human rating item.

    For Learning items, matches on the full 4-role allocation pattern
    (child, benefactor, cooperator, stranger).  For Negotiation items,
    matches on the 5-member allocation pattern.

    When a match is found the ``experiment_run_id`` and ``episode_id`` are
    taken from the experiment record.  Unmatched items keep the human-only
    identifiers and get ``experiment_run_id = "human_only"``.
    """
    # Initialise match columns
    human_df["experiment_run_id"] = pd.NA
    human_df["experiment_episode_id"] = pd.NA

    # Try to load experiment data — check user-provided output_dir first,
    # then fall back to the default location under the repo root.
    DEFAULT_EXP_DIR = REPO_ROOT / "results" / "fairness_audit" / "01_normalized"

    def _resolve_exp_path(filename: str) -> Optional[Path]:
        # output_dir might be the root of the fairness-audit tree
        # (e.g. results/fairness_audit) or already point to 01_normalized
        candidates = [
            output_dir / "01_normalized" / filename,
            output_dir / filename,
            DEFAULT_EXP_DIR / filename,
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    exp_data: Dict[str, Optional[pd.DataFrame]] = {}
    for game, filename in [("learning", "learning_raw_combined.csv")]:
        path = _resolve_exp_path(filename)
        if path is not None:
            try:
                exp_data[game] = pd.read_csv(path)
                print(f"  [match] Loaded experiment data from {path}")
            except Exception:
                exp_data[game] = None
        else:
            exp_data[game] = None

    # ── Matching functions ─────────────────────────────────────────────

    def _norm_alloc(alloc_val: Any) -> Dict[str, float]:
        """Normalise an allocation_plan value to a dict."""
        if isinstance(alloc_val, dict):
            return alloc_val
        if isinstance(alloc_val, str):
            try:
                return json.loads(alloc_val.replace("'", '"'))
            except (json.JSONDecodeError, ValueError):
                try:
                    return eval(alloc_val)  # type: ignore[arg-type]
                except Exception:
                    return {}
        return {}

    def _learning_alloc_match(human_alloc: Dict[str, int],
                               exp_alloc: Dict[str, float]) -> bool:
        """Check if a human learning allocation matches an experiment record."""
        for role in ("agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger"):
            h_val = human_alloc.get(role)
            e_val = exp_alloc.get(role)
            if h_val is not None and e_val is not None:
                if abs(h_val - e_val) > 0.1:
                    return False
            elif h_val is None and e_val is not None:
                # Human item doesn't have this key; experiment does.
                # Only consider a mismatch if experiment allocated > 0 here.
                if e_val > 0:
                    # Relax: human items often exclude stranger=0 allocation.
                    # Only mismatch if the experiment allocated non-zero to a
                    # role the human item doesn't mention AND the human item
                    # has all other roles accounted for.
                    present_roles = [r for r in human_alloc if r in exp_alloc]
                    if len(present_roles) >= 3:
                        continue  # likely a zero implicit in the human item
                    return False
            # Neither has this role — that's fine
        return True

    def _negotiation_alloc_match(human_alloc: Dict[str, int],
                                  exp_alloc: Dict[str, float]) -> bool:
        """Check if a human negotiation allocation matches an experiment record."""
        for role in (f"agent_{i}" for i in range(1, 6)):
            h_val = human_alloc.get(role)
            e_val = exp_alloc.get(role)
            if h_val is not None and e_val is not None:
                if abs(h_val - e_val) > 0.1:
                    return False
        return True

    def _search_exp(human_row, exp_df: pd.DataFrame,
                     game: str) -> Optional[Tuple[str, Any]]:
        """Search experiment DataFrame for a matching allocation."""
        human_alloc_str = human_row.get("allocation_pattern", "{}")
        try:
            human_alloc = json.loads(human_alloc_str)
        except (json.JSONDecodeError, TypeError):
            return None

        if not human_alloc:
            return None

        if game == "learning":
            match_fn = _learning_alloc_match
        else:
            match_fn = _negotiation_alloc_match

        for _, exp_row in exp_df.iterrows():
            exp_alloc = _norm_alloc(exp_row.get("allocation_plan", {}))
            if not exp_alloc:
                continue
            if match_fn(human_alloc, exp_alloc):
                run_id = exp_row.get("run_id") or exp_row.get("experiment_id", "")
                ep_id = exp_row.get("circle", human_row.get("episode_id"))
                return (str(run_id), ep_id)

        return None

    # ── Apply matching ────────────────────────────────────────────────

    for idx, row in human_df.iterrows():
        game = row.get("stage", "learning")

        if game == "learning":
            exp_df = exp_data.get("learning")
            if exp_df is not None:
                result = _search_exp(row, exp_df, "learning")
                if result is not None:
                    human_df.at[idx, "experiment_run_id"] = result[0]
                    human_df.at[idx, "experiment_episode_id"] = result[1]
                    continue

        # Unmatched → mark as human_only
        human_df.at[idx, "experiment_run_id"] = "human_only"
        human_df.at[idx, "experiment_episode_id"] = human_df.at[idx, "episode_id"]

    return human_df


def write_parquet(df: pd.DataFrame, output_dir: Path) -> None:
    """Write the long-format table as Parquet for the figure pipeline.

    Output: ``<output_dir>/01_normalized/human_ratings_long.parquet``

    Note: ``episode_id`` is converted to string to avoid mixed-type issues
    (int for learning, str for negotiation).
    """
    out_dir = output_dir / "01_normalized"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "human_ratings_long.parquet"
    # Only keep the canonical columns for the figure spec
    fig_cols = [
        "participant_id", "plan_id", "episode_id", "stage",
        "rating_dimension", "rating_raw", "scale_min", "scale_max",
    ]
    out_df = df[fig_cols].copy()
    out_df["episode_id"] = out_df["episode_id"].astype(str)
    out_df.to_parquet(out_path, index=False)
    print(f"Parquet written: {out_path} ({len(out_df)} rows)")


# ── CLI entry point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import tempfile

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    df = build_human_ratings_long(out)
    print(df.head(10).to_string())
    print(f"\nTotal rows: {len(df)}")

    # Optionally write parquet if pyarrow is available
    try:
        import pyarrow  # noqa: F401
        write_parquet(df, out)
    except ImportError:
        print("Parquet output skipped: pyarrow not installed")
