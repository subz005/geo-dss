import logging
import os
import time
from functools import lru_cache

from dotenv import load_dotenv

# Same .env convenience as pipeline.gemini_client — a real environment
# variable, if already set, always wins over the .env file.
load_dotenv(override=False)

logger = logging.getLogger(__name__)

# Groq hosts open-weight models on its own fast inference hardware, and
# exposes an OpenAI-compatible chat completions endpoint — same reasoning as
# pipeline.perplexity_client, this reuses the `openai` SDK pointed at Groq's
# base URL instead of pulling in a sixth dependency.
#
# 2026-09-23: verified live against GET /openai/v1/models with a real key —
# Groq's lineup had moved on entirely from the "llama-3.3-70b-versatile" /
# "mixtral-8x7b" era model names this was originally written with (both now
# 404 "model_not_found"). gpt-oss-120b (OpenAI's own open-weight model,
# hosted by Groq) was confirmed working end-to-end against the real
# generate_qualitative_analysis() prompt: valid JSON, all 3 expected keys,
# 5-7 well-formed recommendations. Re-verify against
# https://console.groq.com/docs/models before any future live demo — this
# lineup has already changed once and can again.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL_NAME = "openai/gpt-oss-120b"
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


class _GroqClientAdapter:
    def __init__(self, real_client, model_name):
        self._real_client = real_client
        self._model_name = model_name

    def generate_content(self, prompt):
        return self._real_client.chat.completions.create(
            model=self._model_name,
            messages=[{"role": "user", "content": prompt}],
        )


@lru_cache(maxsize=1)
def _get_client():
    from openai import OpenAI

    # A copied .env.example leaves unused keys blank, so blank counts as missing.
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable is not set. Set it before "
            "calling generate_text() without an injected client."
        )

    real_client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    return _GroqClientAdapter(real_client, GROQ_MODEL_NAME)


def generate_text(prompt: str, client=None) -> str | None:
    """Mirrors pipeline.gemini_client.generate_text's contract exactly (same
    retry/backoff behavior, same None-on-failure fallback instead of raising)
    so callers can treat every platform's client interchangeably — see
    pipeline.llm_providers, which is what actually decides which of these
    get used for a given run based on which API keys are configured."""
    if client is None:
        try:
            client = _get_client()
        except RuntimeError as exc:
            logger.warning(
                "Groq client unavailable, returning None: %s", exc,
            )
            return None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.generate_content(prompt)
            return response.choices[0].message.content
        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Groq call failed (attempt %d/%d): %s",
                    attempt + 1, MAX_RETRIES, exc,
                )
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            logger.error(
                "Groq call failed after %d attempts, giving up: %s",
                MAX_RETRIES, exc,
            )
            return None

    return None
