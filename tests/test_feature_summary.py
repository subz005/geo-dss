from pipeline.feature_summary import build_feature_summary


SAMPLE_FEATURES = {
    "word_count": 450,
    "paragraph_count": 6,
    "avg_sentence_length": 14.2,
    "flesch_kincaid_grade": 8.5,
    "keyword_coverage": 0.75,
    "keyword_density": 0.023,
    "topical_fit_score": 0.62,
    "statistical_evidence": 0.4,
    "authority_citation": 0.3,
    "faq_content": 0.1,
    "query_content_alignment": 0.55,
}


def test_build_feature_summary_includes_key_metrics():
    summary = build_feature_summary(SAMPLE_FEATURES)

    assert "450 words" in summary
    assert "6 paragraphs" in summary
    assert "75%" in summary
    assert "0.62" in summary


def test_build_feature_summary_returns_a_single_string():
    summary = build_feature_summary(SAMPLE_FEATURES)

    assert isinstance(summary, str)
    assert len(summary) > 0
