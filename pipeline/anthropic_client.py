import logging
import os
import time
from functools import lru_cache

from dotenv import load_dotenv

# Same .env convenience as pipeline.gemini_client — a real environment
# variable, if already set, always wins over the .env file.
load_dotenv(override=False)

logger = logging.getLogger(__name__)

# Verify this against https://docs.anthropic.com/en/docs/about-claude/models
# before any live demo — model availability/naming changes over time.
CLAUDE_MODEL_NAME = "claude-3-5-sonnet-20241022"
CLAUDE_MAX_TOKENS = 1024
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


class _AnthropicClientAdapter:
    def __init__(self, real_client, model_name, max_tokens):
        self._real_client = real_client
        self._model_name = model_name
        self._max_tokens = max_tokens

    def generate_content(self, prompt):
        return self._real_client.messages.create(
            model=self._model_name,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )


@lru_cache(maxsize=1)
def _get_client():
    from anthropic import Anthropic

    try:
        api_key = os.environ["ANTHROPIC_API_KEY"]
    except KeyError as exc:
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable is not set. Set it before "
            "calling generate_text() without an injected client."
        ) from exc

    real_client = Anthropic(api_key=api_key)
    return _AnthropicClientAdapter(real_client, CLAUDE_MODEL_NAME, CLAUDE_MAX_TOKENS)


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
                "Anthropic client unavailable, returning None: %s", exc,
            )
            return None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.generate_content(prompt)
            return response.content[0].text
        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Anthropic call failed (attempt %d/%d): %s",
                    attempt + 1, MAX_RETRIES, exc,
                )
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            logger.error(
                "Anthropic call failed after %d attempts, giving up: %s",
                MAX_RETRIES, exc,
            )
            return None

    return None
