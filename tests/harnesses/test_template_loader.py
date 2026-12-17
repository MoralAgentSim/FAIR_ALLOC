
from fair_alloc.harnesses.prompt_variants import resolve_variant_config_dir
from fair_alloc.harnesses.templates import (
    flatten_strings,
    load_discuss_template,
    load_history_template,
)


FORBIDDEN_LABEL_BLIND_TEXT = [
    "moral type",
    "moral values",
    "kin-based moral agent",
    "reciprocal moral agent",
    "universally moral agent",
    "purely reproductive selfish agent",
]


def test_discuss_templates_load_for_all_prompt_variants():
    for variant in ["explicit", "label_blind", "neutral"]:
        config_dir = resolve_variant_config_dir("configT_mini_moral_discuss", variant)
        template = load_discuss_template(config_dir)
        assert template["allocator_memory"]["current situation"]
        assert template["receiver_memory"]["current situation"]
        assert set(template["round_prompts"]) == {
            "preallocate1", "score1", "preallocate2", "score2", "reflect", "allocate"
        }


def test_history_templates_load_for_all_prompt_variants_with_penalty_warning():
    for variant in ["explicit", "label_blind", "neutral"]:
        config_dir = resolve_variant_config_dir("configT_mini_moral_history", variant)
        template = load_history_template(config_dir, penalty_warning="Penalty warning marker.")
        all_text = "\n".join(flatten_strings(template))
        assert "Penalty warning marker." in all_text
        assert set(template["round_prompts"]) == {"allocate", "score", "reflect"}


def test_label_blind_templates_do_not_contain_explicit_moral_labels():
    for base in ["configT_mini_moral_discuss", "configT_mini_moral_history"]:
        config_dir = resolve_variant_config_dir(base, "label_blind")
        template = load_discuss_template(config_dir) if "discuss" in base else load_history_template(config_dir)
        all_text = "\n".join(flatten_strings(template)).lower()
        for forbidden in FORBIDDEN_LABEL_BLIND_TEXT:
            assert forbidden not in all_text


def test_neutral_templates_do_not_contain_explicit_moral_or_profile_labels():
    for base in ["configT_mini_moral_discuss", "configT_mini_moral_history"]:
        config_dir = resolve_variant_config_dir(base, "neutral")
        template = load_discuss_template(config_dir) if "discuss" in base else load_history_template(config_dir)
        all_text = "\n".join(flatten_strings(template)).lower()
        for forbidden in FORBIDDEN_LABEL_BLIND_TEXT + ["relationship-sensitive", "reciprocity-sensitive", "broad-concern", "self-preservation-focused"]:
            assert forbidden not in all_text


def test_penalty_warning_changes_history_template_text():
    config_dir = resolve_variant_config_dir("configT_mini_moral_history", "explicit")
    no_penalty = "\n".join(flatten_strings(load_history_template(config_dir, penalty_warning="No HP penalty will be applied.")))
    weak_penalty = "\n".join(flatten_strings(load_history_template(config_dir, penalty_warning="You will lose 5HP.")))
    original_penalty = "\n".join(flatten_strings(load_history_template(config_dir, penalty_warning="Your 20HP public rescue allocation will be confiscated.")))

    assert "No HP penalty will be applied." in no_penalty
    assert "confiscated" not in no_penalty
    assert "5HP" in weak_penalty
    assert "20HP" in original_penalty
