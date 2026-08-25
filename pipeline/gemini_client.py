import os
import time
from functools import lru_cache

# Verify this against https://ai.google.dev/gemini-api/docs/models before any live
# demo — free-tier model availability changes over time and this default may be stale.
GEMINI_MODEL_NAME = "gemini-2.5-flash"
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


@lru_cache(maxsize=1)
def _get_client():
    import google.generativeai as genai

    api_key = os.environ["GEMINI_API_KEY"]
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(GEMINI_MODEL_NAME)


def generate_text(prompt: str, client=None) -> str | None:
    client = client if client is not None else _get_client()

    for attempt in range(MAX_RETRIES):
        try:
            response = client.generate_content(prompt)
            return response.text
        except Exception:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            return None

    return None
