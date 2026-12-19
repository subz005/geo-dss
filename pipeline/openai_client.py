import logging
import os
import time
from functools import lru_cache

from dotenv import load_dotenv

# Same .env convenience as pipeline.gemini_client — a real environment
# variable, if already set, always wins over the .env file.
load_dotenv(override=False)

logger = logging.getLogger(__name__)

# Verify this against https://platform.openai.com/docs/models before any live
# demo — model availability/naming changes over time.
OPENAI_MODEL_NAME = "gpt-6-luna"
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


class _OpenAIClientAdapter:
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
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY environment variable is not set. Set it before "
            "calling generate_text() without an injected client."
        )

    real_client = OpenAI(api_key=api_key)
    return _OpenAIClientAdapter(real_client, OPENAI_MODEL_NAME)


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
                "OpenAI client unavailable, returning None: %s", exc,
            )
            return None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.generate_content(prompt)
            return response.choices[0].message.content
        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "OpenAI call failed (attempt %d/%d): %s",
                    attempt + 1, MAX_RETRIES, exc,
                )
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            logger.error(
                "OpenAI call failed after %d attempts, giving up: %s",
                MAX_RETRIES, exc,
            )
            return None

    return None
