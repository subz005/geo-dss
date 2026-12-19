import logging
import os
import time
from functools import lru_cache

from dotenv import load_dotenv

# Same .env convenience as pipeline.gemini_client — a real environment
# variable, if already set, always wins over the .env file.
load_dotenv(override=False)

logger = logging.getLogger(__name__)

# Perplexity exposes an OpenAI-compatible chat completions endpoint, so this
# reuses the `openai` SDK pointed at Perplexity's base URL instead of pulling
# in a fifth dependency. Verify the model name against
# https://docs.perplexity.ai/guides/model-cards before any live demo.
PERPLEXITY_BASE_URL = "https://api.perplexity.ai"
PERPLEXITY_MODEL_NAME = "sonar"
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


class _PerplexityClientAdapter:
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
    api_key = os.environ.get("PERPLEXITY_API_KEY")
    if not api_key:
        raise RuntimeError(
            "PERPLEXITY_API_KEY environment variable is not set. Set it before "
            "calling generate_text() without an injected client."
        )

    real_client = OpenAI(api_key=api_key, base_url=PERPLEXITY_BASE_URL)
    return _PerplexityClientAdapter(real_client, PERPLEXITY_MODEL_NAME)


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
                "Perplexity client unavailable, returning None: %s", exc,
            )
            return None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.generate_content(prompt)
            return response.choices[0].message.content
        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Perplexity call failed (attempt %d/%d): %s",
                    attempt + 1, MAX_RETRIES, exc,
                )
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            logger.error(
                "Perplexity call failed after %d attempts, giving up: %s",
                MAX_RETRIES, exc,
            )
            return None

    return None
