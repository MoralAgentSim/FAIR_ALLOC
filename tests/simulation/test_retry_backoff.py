import sys
from pathlib import Path


SRC_PATH = Path(__file__).resolve().parents[2] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from fair_alloc.simulation.agent_decision.retry import retry_backoff_seconds


def test_retry_backoff_uses_retry_after_from_cloudflare_504():
    error = (
        "Error code: 504 - {'status': 504, 'error_name': 'origin_gateway_timeout', "
        "'retryable': True, 'retry_after': 120}"
    )

    assert retry_backoff_seconds(error) == 120


def test_retry_backoff_defaults_to_120_for_timeout_without_retry_after():
    assert retry_backoff_seconds("OpenAI API request timed out") == 120


def test_retry_backoff_defaults_to_120_for_rate_limit_without_retry_after():
    assert retry_backoff_seconds("OpenAI API rate limit exceeded") == 120


def test_retry_backoff_ignores_validation_errors():
    assert retry_backoff_seconds("Invalid JSON: missing action field") is None
