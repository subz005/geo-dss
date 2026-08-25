import re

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
    paragraphs = _split_paragraphs(text) or ([text] if text.strip() else [])

    word_count = len(words)
    avg_sentence_length = word_count / len(sentences) if sentences else 0.0
    paragraph_count = len(paragraphs) if paragraphs else 0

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
