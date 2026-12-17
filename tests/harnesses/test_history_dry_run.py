from fair_alloc.harnesses.cli import build_history_parser, resolve_model_args
from fair_alloc.harnesses.history_runner import build_jobs


def test_history_job_count():
    args = build_history_parser().parse_args(["--run-id", "r1", "--circles", "10"])
    jobs = build_jobs(resolve_model_args(args))
    assert len(jobs) == 1
    assert len(jobs) * 10 * 4 == 40


def test_history_subset_allocator_types_are_supported():
    args = build_history_parser().parse_args([
        "--run-id", "r1",
        "--moral-types", "reproductive_selfish", "universal_group_focused_moral",
        "--circles", "5",
    ])
    jobs = build_jobs(resolve_model_args(args))
    assert jobs[0].moral_types == ("reproductive_selfish", "universal_group_focused_moral")


def test_history_job_captures_reflection_memory_mode():
    args = build_history_parser().parse_args([
        "--run-id", "r1",
        "--reflection-memory-mode", "no_reflection",
    ])
    jobs = build_jobs(resolve_model_args(args))
    assert jobs[0].reflection_memory_mode == "no_reflection"
