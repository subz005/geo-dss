from unittest.mock import patch

import pytest

from pipeline.gemini_client import QuotaExhaustedError, generate_text, MAX_RETRIES


class _FakeResponse:
    def __init__(self, text):
        self.text = text


class _FailNTimesClient:
    def __init__(self, fail_count, success_text="Hello from Gemini"):
        self.fail_count = fail_count
        self.success_text = success_text
        self.call_count = 0

    def generate_content(self, prompt):
        self.call_count += 1
        if self.call_count <= self.fail_count:
            raise RuntimeError("transient API error")
        return _FakeResponse(self.success_text)


def test_generate_text_returns_response_text_on_success():
    fake_client = _FailNTimesClient(fail_count=0)

    result = generate_text("test prompt", client=fake_client)

    assert result == "Hello from Gemini"


def test_generate_text_retries_on_transient_failure_then_succeeds():
    fake_client = _FailNTimesClient(fail_count=1)

    with patch("pipeline.gemini_client.time.sleep"):
        result = generate_text("test prompt", client=fake_client)

    assert result == "Hello from Gemini"
    assert fake_client.call_count == 2


def test_generate_text_returns_none_after_exhausting_retries():
    fake_client = _FailNTimesClient(fail_count=999)

    with patch("pipeline.gemini_client.time.sleep"):
        result = generate_text("test prompt", client=fake_client)

    assert result is None
    assert fake_client.call_count == MAX_RETRIES


class _QuotaExhaustedClient:
    def __init__(self):
        self.call_count = 0

    def generate_content(self, prompt):
        self.call_count += 1
        raise RuntimeError(
            "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED'}}"
        )


def test_generate_text_raises_quota_exhausted_error_immediately_without_retrying():
    fake_client = _QuotaExhaustedClient()

    with patch("pipeline.gemini_client.time.sleep") as fake_sleep:
        with pytest.raises(QuotaExhaustedError):
            generate_text("test prompt", client=fake_client)
        fake_sleep.assert_not_called()

    # no retries burned on a daily quota -- retrying within seconds cannot help
    assert fake_client.call_count == 1
