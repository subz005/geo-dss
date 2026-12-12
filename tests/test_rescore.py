from pipeline.rescore import rescore_with_overrides


def _base_features() -> dict:
    return {
        "word_count": 100.0,
        "avg_sentence_length": 10.0,
        "paragraph_count": 2.0,
        "flesch_kincaid_grade": 5.0,
        "keyword_coverage": 0.1,
        "keyword_density": 0.005,
        "keyword_relevance": {"dashcam": 0.1},
        "topical_fit_score": 0.1,
        "statistical_evidence": 0.1,
        "authority_citation": 0.1,
        "faq_content": 0.0,
        "query_content_alignment": 0.1,
        "competitor_word_count_ratio": 0.2,
        "competitor_keyword_density_ratio": 0.2,
    }


def test_rescore_with_overrides_applies_change_and_recomputes_score():
    base_features = _base_features()

    base_score = rescore_with_overrides(base_features, {})
    improved_score = rescore_with_overrides(base_features, {"word_count": 800.0})

    assert improved_score > base_score


def test_rescore_with_overrides_does_not_mutate_original_features():
    base_features = _base_features()

    rescore_with_overrides(base_features, {"word_count": 800.0})

    assert base_features["word_count"] == 100.0
