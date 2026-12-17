import pytest

from fair_alloc.harnesses.prompt_variants import (
    apply_label_blind,
    CONFIG_ROOT,
    resolve_variant_config_dir,
)


def test_label_blind_removes_direct_moral_type_label():
    text = "You are a reciprocal moral agent. Remember your moral type."
    out = apply_label_blind(text)
    assert "reciprocal moral agent" not in out
    assert "moral type" not in out


def test_resolve_variant_config_dir_returns_base_for_explicit():
    assert resolve_variant_config_dir("configT_mini_moral_discuss", "explicit") == "configT_mini_moral_discuss"


def test_resolve_variant_config_dir_uses_existing_label_blind_copy():
    result = resolve_variant_config_dir("configT_mini_moral_discuss", "label_blind")
    assert result == "configT_mini_moral_discuss_label_blind"
    variant_dir = CONFIG_ROOT / result
    assert variant_dir.is_dir()
    morality_dir = variant_dir / "prompts" / "morality"
    assert (morality_dir / "reproductive_selfish.txt").exists()
    content = (morality_dir / "reproductive_selfish.txt").read_text(encoding="utf-8")
    assert "moral type" not in content


def test_resolve_variant_config_dir_does_not_create_missing_config(tmp_path, monkeypatch):
    monkeypatch.setattr("fair_alloc.harnesses.prompt_variants.CONFIG_ROOT", tmp_path)
    (tmp_path / "configT_mini_moral_discuss").mkdir()

    with pytest.raises(FileNotFoundError):
        resolve_variant_config_dir("configT_mini_moral_discuss", "label_blind")

    assert not (tmp_path / "configT_mini_moral_discuss_label_blind").exists()
