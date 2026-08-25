import numpy as np

from pipeline.rescore import rescore_with_overrides


class _FakeModel:
    def predict_proba(self, X):
        total = X.sum()
        probability = min(max(total / 100.0, 0.0), 1.0)
        return np.array([[1 - probability, probability]])


def _base_features() -> dict:
    return {
        name: 0.0
        for name in [
            "word_count", "avg_sentence_length", "paragraph_count", "total_keyword_hits",
            "unique_keywords_hit", "keyword_density", "keyword_coverage",
            "flesch_kincaid_grade", "topical_fit_score", "statistical_evidence",
            "authority_citation", "faq_content", "query_content_alignment",
        ]
    }


def test_rescore_with_overrides_applies_change_and_recomputes_score():
    artifact = {"model": _FakeModel()}
    base_features = _base_features()

    base_score = rescore_with_overrides(base_features, {}, artifact=artifact)
    improved_score = rescore_with_overrides(base_features, {"word_count": 50.0}, artifact=artifact)

    assert improved_score > base_score


def test_rescore_with_overrides_does_not_mutate_original_features():
    artifact = {"model": _FakeModel()}
    base_features = _base_features()

    rescore_with_overrides(base_features, {"word_count": 50.0}, artifact=artifact)

    assert base_features["word_count"] == 0.0
