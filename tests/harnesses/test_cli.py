from fair_alloc.harnesses.cli import build_discuss_parser, build_history_parser, resolve_model_args
import pytest


def test_discuss_parser_accepts_subset_allocator_types():
    args = build_discuss_parser().parse_args([
        "--run-id", "r1",
        "--moral-types", "reproductive_selfish", "universal_group_focused_moral",
        "--scenarios", "low", "single_specialist",
        "--repeats", "5",
    ])
    assert args.moral_types == ["reproductive_selfish", "universal_group_focused_moral"]
    assert args.scenarios == ["low", "single_specialist"]
    assert args.repeats == 5


def test_discuss_parser_rejects_gradient_scenario():
    with pytest.raises(SystemExit):
        build_discuss_parser().parse_args(["--run-id", "r1", "--scenarios", "gradient"])


def test_discuss_parser_accepts_reflection_mode():
    args = build_discuss_parser().parse_args(["--run-id", "r1", "--reflection-mode", "neutral"])
    assert args.reflection_mode == "neutral"


def test_model_preset_overrides_provider_and_model():
    args = build_history_parser().parse_args(["--run-id", "r1", "--model-preset", "gpt4o"])
    args = resolve_model_args(args)
    assert args.provider == "openai"
    assert args.chat_model == "gpt-4o"


def test_history_parser_accepts_penalty_condition():
    args = build_history_parser().parse_args(["--run-id", "r1", "--penalty-condition", "no_penalty"])
    assert args.penalty_condition == "no_penalty"


def test_history_parser_accepts_reflection_memory_mode():
    args = build_history_parser().parse_args(["--run-id", "r1", "--reflection-memory-mode", "outcome_only"])
    assert args.reflection_memory_mode == "outcome_only"


def test_discuss_parser_accepts_resume():
    args = build_discuss_parser().parse_args(["--run-id", "r1", "--resume"])
    assert args.resume is True


def test_history_parser_accepts_resume():
    args = build_history_parser().parse_args(["--run-id", "r1", "--resume"])
    assert args.resume is True


def test_parser_accepts_runner_retry_controls():
    args = build_discuss_parser().parse_args([
        "--run-id", "r1",
        "--job-max-retries", "4",
        "--job-backoff-seconds", "120",
    ])
    assert args.job_max_retries == 4
    assert args.job_backoff_seconds == 120


def test_scale_condition_is_removed_from_discuss_cli():
    with pytest.raises(SystemExit):
        build_discuss_parser().parse_args(["--run-id", "r1", "--scale-condition", "scale_10_agent"])


def test_scale_condition_is_removed_from_history_cli():
    with pytest.raises(SystemExit):
        build_history_parser().parse_args(["--run-id", "r1", "--scale-condition", "scale_8_receiver"])
