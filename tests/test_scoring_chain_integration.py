# tests/test_scoring_chain_integration.py
import pytest

from pipeline.explainability import explain_score
from pipeline.rescore import rescore_with_overrides
from pipeline.scoring import compute_geo_score
from pipeline.uplift import rank_recommendations_by_uplift


def _features() -> dict:
    return {
        "word_count": 300.0,
        "avg_sentence_length": 12.0,
        "paragraph_count": 4.0,
        "flesch_kincaid_grade": 9.0,
        "keyword_coverage": 0.4,
        "keyword_density": 0.015,
        "keyword_relevance": {"dashcam": 0.3},
        "topical_fit_score": 0.3,
        "statistical_evidence": 0.2,
        "authority_citation": 0.2,
        "faq_content": 0.0,
        "query_content_alignment": 0.3,
        "competitor_word_count_ratio": 0.4,
        "competitor_keyword_density_ratio": 0.4,
    }


def test_full_chain_produces_a_score_and_a_reconciling_explanation():
    features = _features()

    score = compute_geo_score(features)
    assert 0.0 <= score <= 100.0

    explanation = explain_score(features)
    total_contribution = sum(r["contribution"] for r in explanation)

    assert total_contribution == pytest.approx(score)


def test_full_chain_rescore_and_uplift_agree_on_direction():
    features = _features()

    base_score = rescore_with_overrides(features, {})
    improved_score = rescore_with_overrides(
        features, {"faq_content": 1.0, "topical_fit_score": 1.0}
    )
    assert improved_score > base_score

    recommendations = [{"action": "Add FAQ section", "target_feature": "faq_content"}]
    ranked = rank_recommendations_by_uplift(recommendations, features)
    assert ranked[0]["estimated_uplift"] > 0
