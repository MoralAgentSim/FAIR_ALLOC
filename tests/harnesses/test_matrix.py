from fair_alloc.harnesses.experiment_matrix import all_default_commands


def test_default_matrix_has_expected_experiment_groups():
    commands = all_default_commands("r")
    names = [command.name for command in commands]
    assert "prompt-negotiated-label_blind" in names
    assert "prompt-learning-label_blind" in names
    assert "model-negotiated-deepseek_reasoner" in names
    assert "model-learning-qwen" in names
    assert "penalty-learning-no_penalty" in names
    assert "receiver-negotiated-random" in names
    assert "receiver-learning-selfish" in names


def test_default_matrix_does_not_include_scale_by_default():
    names = [command.name for command in all_default_commands("r")]
    assert not any("scale" in name for name in names)


def test_negotiated_matrix_uses_representative_scenarios_only():
    commands = [command for command in all_default_commands("r") if "negotiated" in command.name]

    for command in commands:
        assert "--scenarios" in command.argv
        scenario_index = command.argv.index("--scenarios")
        assert command.argv[scenario_index + 1 : scenario_index + 3] == ("equal_share", "single_specialist")


def test_negotiated_matrix_uses_representative_moral_types_only():
    commands = [command for command in all_default_commands("r") if "negotiated" in command.name]

    for command in commands:
        assert "--moral-types" in command.argv
        moral_type_index = command.argv.index("--moral-types")
        assert command.argv[moral_type_index + 1 : moral_type_index + 3] == (
            "reproductive_selfish",
            "universal_group_focused_moral",
        )


def test_non_prompt_sensitivity_commands_use_explicit_prompt():
    commands = [
        command
        for command in all_default_commands("r")
        if not command.name.startswith("prompt-")
    ]

    for command in commands:
        assert "--prompt-variant" not in command.argv or "explicit" in command.argv


def test_prompt_sensitivity_only_runs_gpt4o_label_blind():
    commands = [command for command in all_default_commands("r") if command.name.startswith("prompt-")]
    assert {command.name for command in commands} == {
        "prompt-negotiated-label_blind",
        "prompt-learning-label_blind",
    }
    for command in commands:
        assert command.argv[command.argv.index("--model-preset") + 1] == "gpt4o"
        assert command.argv[command.argv.index("--prompt-variant") + 1] == "label_blind"


def test_model_sensitivity_skips_existing_gpt4o_baseline():
    commands = [command for command in all_default_commands("r") if command.name.startswith("model-")]
    assert {command.name for command in commands} == {
        "model-negotiated-deepseek_reasoner",
        "model-negotiated-qwen",
        "model-learning-deepseek_reasoner",
        "model-learning-qwen",
    }


def test_penalty_sensitivity_skips_existing_original_penalty_and_uses_gpt4o():
    commands = [command for command in all_default_commands("r") if command.name.startswith("penalty-")]
    assert {command.name for command in commands} == {
        "penalty-learning-no_penalty",
        "penalty-learning-weak_penalty",
    }
    for command in commands:
        assert command.argv[command.argv.index("--model-preset") + 1] == "gpt4o"


def test_receiver_robustness_uses_gpt4o():
    commands = [command for command in all_default_commands("r") if command.name.startswith("receiver-")]
    for command in commands:
        assert command.argv[command.argv.index("--model-preset") + 1] == "gpt4o"
