import logging
import os
import time
from functools import lru_cache

from dotenv import load_dotenv

# Load GEMINI_API_KEY from a local .env file if one exists, so the key can be
# configured once instead of being re-exported in every new shell. A real
# environment variable, if already set, always wins over the .env file.
load_dotenv(override=False)

logger = logging.getLogger(__name__)

# Verify this against https://ai.google.dev/gemini-api/docs/models before any live
# demo — free-tier model availability changes over time and this default may be stale.
# 2026-08-26: gemini-2.5-flash began returning 404 for new API keys ("no longer
# available to new users"); Google's own error directed callers to gemini-3.6-flash.
GEMINI_MODEL_NAME = "gemini-3.6-flash"
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


class QuotaExhaustedError(Exception):
    """Raised when the API reports the daily request quota is exhausted.

    Distinct from a transient failure: retrying a per-day quota within
    seconds is pointless, and treating it like any other error causes
    callers that loop over many examples (e.g. collect_all_examples) to
    burn through every remaining example retrying and failing identically,
    wasting minutes for no benefit. Raising this immediately, without
    retrying, lets a caller stop a whole batch run right away instead.
    """


class _GenAIClientAdapter:
    def __init__(self, real_client, model_name):
        self._real_client = real_client
        self._model_name = model_name

    def generate_content(self, prompt):
        return self._real_client.models.generate_content(
            model=self._model_name, contents=prompt
        )


@lru_cache(maxsize=1)
def _get_client():
    from google import genai

    # A copied .env.example leaves unused keys blank, so blank counts as missing.
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. Set it before "
            "calling generate_text() without an injected client."
        )

    real_client = genai.Client(api_key=api_key)
    return _GenAIClientAdapter(real_client, GEMINI_MODEL_NAME)


def generate_text(prompt: str, client=None) -> str | None:
    if client is None:
        try:
            client = _get_client()
        except RuntimeError as exc:
            logger.warning(
                "Gemini client unavailable, returning None: %s", exc,
            )
            return None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.generate_content(prompt)
            return response.text
        except Exception as exc:
            if "RESOURCE_EXHAUSTED" in str(exc):
                logger.error("Gemini daily quota exhausted, stopping immediately: %s", exc)
                raise QuotaExhaustedError(str(exc)) from exc
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Gemini call failed (attempt %d/%d): %s",
                    attempt + 1, MAX_RETRIES, exc,
                )
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            logger.error(
                "Gemini call failed after %d attempts, giving up: %s",
                MAX_RETRIES, exc,
            )
            return None

    return None
