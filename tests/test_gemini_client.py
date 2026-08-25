from unittest.mock import patch

from pipeline.gemini_client import generate_text, MAX_RETRIES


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
