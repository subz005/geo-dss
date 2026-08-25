import hashlib

from sqlalchemy.orm import Session

from db.models import GeminiResponseCache
from pipeline.gemini_client import generate_text


def _hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def cached_generate_text(
    prompt: str, session: Session | None = None, generate_fn=generate_text
) -> str | None:
    if session is not None:
        cache_key = _hash_prompt(prompt)
        cached = session.query(GeminiResponseCache).filter_by(cache_key=cache_key).first()
        if cached is not None:
            return cached.response_text

    response_text = generate_fn(prompt)

    if session is not None and response_text is not None:
        session.add(
            GeminiResponseCache(cache_key=_hash_prompt(prompt), response_text=response_text)
        )
        session.commit()

    return response_text
