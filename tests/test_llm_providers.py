from pipeline.llm_providers import get_available_platforms, get_primary_platform


def _clear_all_keys(monkeypatch):
    for env_var in (
        "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "PERPLEXITY_API_KEY", "GROQ_API_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)


def test_get_available_platforms_returns_only_gemini_when_only_gemini_key_set(monkeypatch):
    _clear_all_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    platforms = get_available_platforms()

    assert [name for name, _ in platforms] == ["gemini"]


def test_get_available_platforms_returns_none_when_no_keys_set(monkeypatch):
    _clear_all_keys(monkeypatch)

    platforms = get_available_platforms()

    assert platforms == []


def test_get_available_platforms_includes_every_configured_platform(monkeypatch):
    _clear_all_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")

    platforms = get_available_platforms()

    assert {name for name, _ in platforms} == {"gemini", "anthropic"}


def test_get_available_platforms_activating_more_keys_does_not_remove_earlier_ones(monkeypatch):
    _clear_all_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    baseline = {name for name, _ in get_available_platforms()}

    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    expanded = {name for name, _ in get_available_platforms()}

    assert baseline == {"gemini"}
    assert expanded == {"gemini", "openai"}


def test_get_primary_platform_prefers_gemini_when_multiple_configured(monkeypatch):
    _clear_all_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    name, _ = get_primary_platform()

    assert name == "gemini"


def test_get_primary_platform_falls_back_to_gemini_client_when_nothing_configured(monkeypatch):
    _clear_all_keys(monkeypatch)

    name, generate_fn = get_primary_platform()

    assert name == "gemini"
    assert generate_fn is not None
