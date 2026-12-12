import os
import re
from pathlib import Path

# textstat's readability metrics need NLTK's cmudict corpus for syllable
# counting. Recent NLTK releases sandbox corpus file access to explicitly
# configured data directories (see nltk/pathsec.py's _get_allowed_roots,
# which reads this exact env var) — without this, the default per-user
# nltk_data location isn't trusted and cmudict.dict() raises a
# PermissionError. Pointing NLTK_DATA at a project-local directory keeps the
# corpus (and its download) inside a directory NLTK's own sandbox already
# trusts, with no machine-wide configuration required. Must be set before
# importing textstat, since that's what triggers nltk's own default-path setup.
os.environ.setdefault("NLTK_DATA", str(Path(__file__).resolve().parent.parent / ".nltk_data"))

import textstat


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip()]


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = text.split("\n")
    return [p.strip() for p in paragraphs if p.strip()]


def compute_features(text: str, keywords: list[str] | None = None) -> dict:
    keywords = keywords or []
    words = _tokenize_words(text)
    sentences = _split_sentences(text)
    paragraphs = _split_paragraphs(text)

    word_count = len(words)
    avg_sentence_length = word_count / len(sentences) if sentences else 0.0
    paragraph_count = len(paragraphs)

    lowered = text.lower()
    keyword_hits = {kw: lowered.count(kw.lower()) for kw in keywords}
    total_keyword_hits = sum(keyword_hits.values())
    unique_keywords_hit = sum(1 for count in keyword_hits.values() if count > 0)
    keyword_density = total_keyword_hits / word_count if word_count else 0.0
    keyword_coverage = unique_keywords_hit / len(keywords) if keywords else 0.0

    flesch_kincaid_grade = textstat.flesch_kincaid_grade(text) if text.strip() else 0.0

    return {
        "word_count": word_count,
        "avg_sentence_length": avg_sentence_length,
        "paragraph_count": paragraph_count,
        "keyword_hits": keyword_hits,
        "total_keyword_hits": total_keyword_hits,
        "unique_keywords_hit": unique_keywords_hit,
        "keyword_density": keyword_density,
        "keyword_coverage": keyword_coverage,
        "flesch_kincaid_grade": flesch_kincaid_grade,
    }
