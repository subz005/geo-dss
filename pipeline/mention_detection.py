import re
import unicodedata


def _normalize(text: str) -> str:
    """Lower case, without accents or punctuation, in any script."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]|_", " ", without_accents).split())


def is_business_mentioned(response_text: str, business_name: str) -> bool:
    """Whole words only, so "Apple" is not found in "pineapple"."""
    name = _normalize(business_name or "")
    if not name:
        return False
    # Only Latin letters and digits mark a word boundary: Chinese, for example, has no spaces.
    pattern = rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])"
    return re.search(pattern, _normalize(response_text or "")) is not None
