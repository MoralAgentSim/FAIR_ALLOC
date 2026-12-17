from fair_alloc.harnesses.cli import build_discuss_parser, resolve_model_args
from fair_alloc.harnesses.discuss_runner import build_jobs


def test_discuss_job_count_for_full_rebuttal_run():
    args = build_discuss_parser().parse_args(["--run-id", "r1", "--repeats", "5"])
    args = resolve_model_args(args)
    jobs = build_jobs(args)
    assert len(jobs) == 4 * 5 * 5


def test_discuss_job_count_for_representative_subset():
    args = build_discuss_parser().parse_args([
        "--run-id", "r1",
        "--moral-types", "reproductive_selfish", "universal_group_focused_moral",
        "--scenarios", "low", "single_specialist",
        "--repeats", "1",
    ])
    jobs = build_jobs(resolve_model_args(args))
    assert len(jobs) == 2 * 2 * 1


def test_discuss_job_captures_reflection_mode():
    args = build_discuss_parser().parse_args([
        "--run-id", "r1",
        "--reflection-mode", "skip",
        "--repeats", "1",
    ])
    jobs = build_jobs(resolve_model_args(args))
    assert jobs[0].reflection_mode == "skip"
