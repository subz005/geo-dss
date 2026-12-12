from unittest.mock import patch

from pipeline.gemini_cache import cached_generate_text
from db.session import make_session_factory


def test_cached_generate_text_uses_cache_and_skips_second_call():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    call_count = {"count": 0}

    def fake_generate(prompt):
        call_count["count"] += 1
        return "cached response"

    first = cached_generate_text("test prompt", session=session, generate_fn=fake_generate)
    second = cached_generate_text("test prompt", session=session, generate_fn=fake_generate)

    assert first == "cached response"
    assert second == "cached response"
    assert call_count["count"] == 1


def test_cached_generate_text_does_not_cache_failures():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    call_count = {"count": 0}

    def fake_generate(prompt):
        call_count["count"] += 1
        return None

    first = cached_generate_text("test prompt", session=session, generate_fn=fake_generate)
    second = cached_generate_text("test prompt", session=session, generate_fn=fake_generate)

    assert first is None
    assert second is None
    assert call_count["count"] == 2


def test_cached_generate_text_without_session_always_calls():
    call_count = {"count": 0}

    def fake_generate(prompt):
        call_count["count"] += 1
        return "response"

    cached_generate_text("test prompt", session=None, generate_fn=fake_generate)
    cached_generate_text("test prompt", session=None, generate_fn=fake_generate)

    assert call_count["count"] == 2


def test_cached_generate_text_different_prompts_get_different_cache_entries():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    call_count = {"count": 0}

    def fake_generate(prompt):
        call_count["count"] += 1
        return f"response to {prompt}"

    cached_generate_text("prompt A", session=session, generate_fn=fake_generate)
    cached_generate_text("prompt B", session=session, generate_fn=fake_generate)

    assert call_count["count"] == 2


def test_cached_generate_text_survives_cache_write_failure():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    def fake_generate(prompt):
        return "a fresh response"

    with patch.object(session, "commit", side_effect=RuntimeError("simulated db failure")):
        result = cached_generate_text("test prompt", session=session, generate_fn=fake_generate)

    assert result == "a fresh response"


def test_cached_generate_text_scopes_cache_key_by_model_name():
    """Switching platforms (e.g. Gemini -> Groq as a quota fallback) must
    not replay the other platform's cached answer for the same prompt --
    each model_name gets its own cache entry."""
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    def fake_gemini(prompt):
        return "gemini's answer"

    def fake_groq(prompt):
        return "groq's answer"

    gemini_result = cached_generate_text(
        "test prompt", session=session, generate_fn=fake_gemini, model_name="gemini-3.6-flash"
    )
    groq_result = cached_generate_text(
        "test prompt", session=session, generate_fn=fake_groq, model_name="groq"
    )

    assert gemini_result == "gemini's answer"
    assert groq_result == "groq's answer"


def test_cached_generate_text_defaults_to_gemini_model_name_when_unspecified():
    """Backward compatibility: a caller that doesn't pass model_name (e.g.
    existing direct-Gemini usage) keeps hitting the same cache entries as
    before this parameter was added."""
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    call_count = {"count": 0}

    def fake_generate(prompt):
        call_count["count"] += 1
        return "cached response"

    first = cached_generate_text("test prompt", session=session, generate_fn=fake_generate)
    second = cached_generate_text(
        "test prompt", session=session, generate_fn=fake_generate, model_name="gemini-3.6-flash"
    )

    assert first == second == "cached response"
    assert call_count["count"] == 1
