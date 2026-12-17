import re
import time
from collections.abc import Callable


DEFAULT_JOB_BACKOFF_SECONDS = 120
DEFAULT_JOB_MAX_RETRIES = 8


def retry_backoff_seconds(error_text: str | None) -> int | None:
    if not error_text:
        return None

    retry_after = re.search(r"['\"]?retry_after['\"]?\s*[:=]\s*['\"]?(\d+)", error_text)
    if retry_after:
        return max(1, int(retry_after.group(1)))

    lowered = error_text.lower()
    transient_markers = [
        "error code: 504",
        "status': 504",
        '"status": 504',
        "gateway time-out",
        "gateway timeout",
        "rate limit",
        "ratelimit",
        "timed out",
        "timeout",
        "apitimeouterror",
        "apiconnectionerror",
    ]
    if any(marker in lowered for marker in transient_markers):
        return DEFAULT_JOB_BACKOFF_SECONDS
    return None


def run_job_with_retries(
    job_fn: Callable[[], None],
    *,
    job_label: str,
    max_retries: int = DEFAULT_JOB_MAX_RETRIES,
    sleeper: Callable[[int], None] = time.sleep,
) -> None:
    attempts = 0
    while True:
        try:
            job_fn()
            return
        except Exception as exc:
            attempts += 1
            error_text = str(exc)
            backoff_seconds = retry_backoff_seconds(error_text)
            if backoff_seconds is None or attempts > max_retries:
                raise
            print(
                f"[runner-retry] {job_label} failed with transient API error; "
                f"sleeping {backoff_seconds}s before retry {attempts}/{max_retries}",
                flush=True,
            )
            sleeper(backoff_seconds)
