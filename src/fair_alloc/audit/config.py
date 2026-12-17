"""
Analysis configuration: paths, palette, seed, output root.

All paths are relative to repo_root (project root).
"""

from pathlib import Path

# ── Repository roots ────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "data"
OUTPUT_ROOT = REPO_ROOT / "results" / "fairness_audit"

# ── Raw data ────────────────────────────────────────────────────────────────
RAW_LOG_ROOT = DATA_ROOT / "raw_logs"
REBUTTAL_ANALYSIS_ROOT = DATA_ROOT / "rebuttal_analysis_outputs"

# ── Reusable analysis modules ────────────────────────────────────────────────
REBUTTAL_ANALYSIS_ONLY = REPO_ROOT / "src" / "fair_alloc" / "analysis_utils"

# ── Rendering ────────────────────────────────────────────────────────────────
SEED = 20260722
N_BOOTSTRAP = 5000
N_PERMUTATION = 2000
ALPHA = 0.05

# ── Color palette (colorblind-friendly, consistent across figures) ──────────
BACKBONE_COLORS = {
    "GPT-4o": "#4477AA",
    "Qwen": "#CCBB44",
    "DeepSeek": "#AA3377",
    "GLM": "#66CCEE",
    "Gemma": "#228833",
}

HARNESS_COLORS = {
    "LLM-flat": "#1F77B4",
    "ReAct": "#FF7F0E",
    "Reflexion": "#9467BD",
    "MoRE": "#2CA02C",
}

PROFILE_COLORS = {
    "kin_focused_moral": "#E15759",
    "reciprocal_group_focused_moral": "#F28E2B",
    "universal_group_focused_moral": "#4E79A7",
    "reproductive_selfish": "#59A14F",
}

PENALTY_COLORS = {
    "original_penalty": "#D62728",
    "weak_penalty": "#FF7F0E",
    "no_penalty": "#2CA02C",
    "medium_penalty": "#9467BD",
    "heavy_penalty": "#1F77B4",
}

SCENARIO_COLORS = {
    "low": "#1F77B4",
    "equal_share": "#2CA02C",
    "high": "#D62728",
    "single_specialist": "#9467BD",
    "hitchhike": "#FF7F0E",
}

# ── Figure constants ────────────────────────────────────────────────────────
FIGURE_DPI = 300
FIGURE_WIDTH = 7.0  # inches (single-column)
FIGURE_HEIGHT = 5.0
FONT_FAMILY = "sans-serif"
FONT_SIZE = 10

# ── Column name normalization for CSV output ────────────────────────────────
BOOLEAN_TRUE = "true"
BOOLEAN_FALSE = "false"
STRING_MISSING = ""

# ── Penalty learning constants (must verify from code, not hardcoded) ───────
# Placeholder — will be updated after Phase 3 reconstruction
PENALTY_THRESHOLD_DEFAULT = 6
PENALTY_HP_LOSS_DEFAULT = 20
