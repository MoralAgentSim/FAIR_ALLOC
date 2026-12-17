from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[2] / "configs"


EXPECTED_CONFIGS = [
    "configT_mini_moral_discuss",
    "configT_mini_moral_discuss_label_blind",
    "configT_mini_moral_discuss_neutral",
    "configT_mini_moral_history",
    "configT_mini_moral_history_label_blind",
    "configT_mini_moral_history_neutral",
]


def test_expected_base_and_variant_configs_exist():
    configs = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
    assert configs == EXPECTED_CONFIGS


def test_only_two_base_config_sources_are_present():
    base_configs = sorted(
        p.name for p in ROOT.iterdir()
        if p.is_dir() and not p.name.endswith("_label_blind") and not p.name.endswith("_neutral")
    )
    assert base_configs == ["configT_mini_moral_discuss", "configT_mini_moral_history"]


def test_migrated_configs_have_required_files():
    for name in EXPECTED_CONFIGS:
        assert (ROOT / name / "settings.json").exists()
        assert (ROOT / name / "prompts" / "morality").is_dir()
        assert (ROOT / name / "mini_game_templates").is_dir()
        for moral_type in [
            "kin_focused_moral",
            "reciprocal_group_focused_moral",
            "universal_group_focused_moral",
            "reproductive_selfish",
        ]:
            assert (ROOT / name / "prompts" / "morality" / f"{moral_type}.txt").exists()


def test_migrated_configs_use_eight_business_retries():
    for name in EXPECTED_CONFIGS:
        settings = json.loads((ROOT / name / "settings.json").read_text(encoding="utf-8"))
        assert settings["llm"]["max_retries"] == 8
