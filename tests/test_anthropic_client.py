from unittest.mock import patch

from pipeline.anthropic_client import generate_text, MAX_RETRIES


class _FakeThinkingBlock:
    type = "thinking"
    thinking = ""


class _FakeContentBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text):
        self.content = [_FakeThinkingBlock(), _FakeContentBlock(text)]


class _FailNTimesClient:
    def __init__(self, fail_count, success_text="Hello from Claude"):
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

    assert result == "Hello from Claude"


def test_generate_text_retries_on_transient_failure_then_succeeds():
    fake_client = _FailNTimesClient(fail_count=1)

    with patch("pipeline.anthropic_client.time.sleep"):
        result = generate_text("test prompt", client=fake_client)

    assert result == "Hello from Claude"
    assert fake_client.call_count == 2


def test_generate_text_returns_none_after_exhausting_retries():
    fake_client = _FailNTimesClient(fail_count=999)

    with patch("pipeline.anthropic_client.time.sleep"):
        result = generate_text("test prompt", client=fake_client)

    assert result is None
    assert fake_client.call_count == MAX_RETRIES


def test_generate_text_returns_none_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from pipeline.anthropic_client import _get_client
    _get_client.cache_clear()

    result = generate_text("test prompt")

    assert result is None
