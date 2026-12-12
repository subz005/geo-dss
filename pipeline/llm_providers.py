# pipeline/llm_providers.py
"""Registry of available LLM platforms for the current run. "Available"
means the platform's API key is present in the environment (a real env var,
or the project's .env file) — a deployment with only GEMINI_API_KEY set runs
on Gemini alone, identical to how the system behaved before this module
existed; adding more keys activates more platforms automatically, with no
code changes required anywhere else. This is what lets the system be built
to support all four platforms named in the IR while only ever actually
calling whichever ones the operator can afford."""
import os

from dotenv import load_dotenv

from pipeline import anthropic_client, gemini_client, groq_client, openai_client, perplexity_client

load_dotenv(override=False)

# Order matters only for get_primary_platform() — Gemini first preserves
# today's single-key behavior as the default whenever Gemini is configured.
# groq is appended last: it's an open-source-model provider added as extra
# free-tier capacity (Groq's free tier has no billing quota to exhaust the
# way Gemini's daily limit does), not a replacement for Gemini as the
# preferred default — leave GEMINI_API_KEY blank and set only GROQ_API_KEY
# if a demo specifically needs to force Groq to be primary.
_PROVIDERS = [
    ("gemini", "GEMINI_API_KEY", gemini_client.generate_text),
    ("openai", "OPENAI_API_KEY", openai_client.generate_text),
    ("anthropic", "ANTHROPIC_API_KEY", anthropic_client.generate_text),
    ("perplexity", "PERPLEXITY_API_KEY", perplexity_client.generate_text),
    ("groq", "GROQ_API_KEY", groq_client.generate_text),
]


def get_available_platforms() -> list[tuple[str, object]]:
    """[(platform_name, generate_fn), ...] for every platform whose API key
    is currently set. Used for mention-detection stability sampling, where
    querying multiple platforms is the actual point (Objective 1)."""
    return [
        (name, generate_fn)
        for name, env_var, generate_fn in _PROVIDERS
        if os.environ.get(env_var)
    ]


def get_primary_platform() -> tuple[str, object]:
    """The one platform used for qualitative generation (visibility
    explanation, recommendations, content suggestions). Deliberately kept to
    a single platform regardless of how many are configured, so a run's cost
    doesn't multiply with every additional key — see pipeline.run_analysis.
    Falls back to Gemini's client (which itself degrades to None on a
    missing key, never raises) if nothing is configured at all."""
    available = get_available_platforms()
    if available:
        return available[0]
    return "gemini", gemini_client.generate_text
