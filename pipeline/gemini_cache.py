# pipeline/gemini_cache.py
import hashlib

from sqlalchemy.orm import Session

from db.models import GeminiResponseCache
from pipeline.gemini_client import GEMINI_MODEL_NAME, generate_text


def _hash_prompt(prompt: str, model_name: str) -> str:
    return hashlib.sha256(f"{model_name}:{prompt}".encode("utf-8")).hexdigest()


def cached_generate_text(
    prompt: str,
    session: Session | None = None,
    generate_fn=generate_text,
    model_name: str = GEMINI_MODEL_NAME,
) -> str | None:
    """model_name scopes the cache key to whichever platform/model is
    actually answering. Defaults to Gemini's model name for backward
    compatibility with callers that don't pass one (e.g. existing tests and
    any direct Gemini-only usage), but pipeline.run_analysis passes the
    resolved platform name explicitly — without that, a prompt cached while
    Gemini was primary would be silently replayed as the answer after
    switching to a different platform (e.g. Groq as a quota fallback), and
    vice versa, since both would otherwise collide on the same cache key."""
    if session is not None:
        cache_key = _hash_prompt(prompt, model_name)
        cached = session.query(GeminiResponseCache).filter_by(cache_key=cache_key).first()
        if cached is not None:
            return cached.response_text

    response_text = generate_fn(prompt)

    if session is not None and response_text is not None:
        try:
            session.add(
                GeminiResponseCache(
                    cache_key=_hash_prompt(prompt, model_name), response_text=response_text
                )
            )
            session.commit()
        except Exception:
            session.rollback()

    return response_text
