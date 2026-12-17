"""test_app_common.py — 验证共享模块的路径锚定、顺序与 to_num。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis" / "appendix" / "scripts"))
import pandas as pd
import pytest

import app_common as A


def test_repo_root_anchored():
    assert (A.REPO_ROOT / "configs").is_dir()
    assert (A.REPO_ROOT / "results" / "fairness_audit").is_dir()


def test_appendix_dirs_exist():
    for d in (A.FIG_DIR, A.TAB_DIR, A.DATA_DIR):
        assert d.is_dir(), d


def test_backbone_order_complete():
    assert A.BACKBONE_ORDER == ["GPT-4o", "Qwen", "DeepSeek", "GLM", "Gemma"]


def test_condition_order_uses_en_dash():
    assert "MoRE–Kin" in A.CONDITION_ORDER
    assert "MoRE-Kin" not in A.CONDITION_ORDER  # ASCII hyphen wrong


def test_to_num_coerces_empty_strings():
    s = pd.Series(["0.5773502691896258", "", "1.0", "abc"])
    out = A.to_num(s)
    assert out.isna().sum() == 2
    assert out.iloc[0] == pytest.approx(0.5773502691896258)
