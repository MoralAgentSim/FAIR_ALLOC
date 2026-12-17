import pytest

from fair_alloc.harnesses.runner_retry import (
    retry_backoff_seconds,
    run_job_with_retries,
)


def test_runner_retry_backoff_uses_retry_after():
    error = (
        "Error code: 504 - {'status': 504, 'retryable': True, "
        "'retry_after': 120, 'error_name': 'origin_gateway_timeout'}"
    )

    assert retry_backoff_seconds(error) == 120


def test_runner_retry_backoff_defaults_for_transient_api_errors():
    assert retry_backoff_seconds("OpenAI API request timed out") == 120
    assert retry_backoff_seconds("OpenAI API rate limit exceeded") == 120


def test_runner_retry_backoff_ignores_non_transient_errors():
    assert retry_backoff_seconds("Invalid JSON: missing action field") is None


def test_run_job_with_retries_sleeps_and_retries_transient_error():
    calls = []
    sleeps = []

    def flaky_job():
        calls.append("call")
        if len(calls) == 1:
            raise RuntimeError("Error code: 504 - {'retry_after': 120}")

    run_job_with_retries(
        flaky_job,
        job_label="job-a",
        max_retries=2,
        sleeper=sleeps.append,
    )

    assert len(calls) == 2
    assert sleeps == [120]


def test_run_job_with_retries_does_not_sleep_for_non_transient_error():
    sleeps = []

    def broken_job():
        raise RuntimeError("programming error")

    with pytest.raises(RuntimeError):
        run_job_with_retries(
            broken_job,
            job_label="job-a",
            max_retries=2,
            sleeper=sleeps.append,
        )

    assert sleeps == []
