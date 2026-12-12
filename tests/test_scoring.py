import pytest

from pipeline.scoring import (
    ai_visibility_estimate,
    compute_geo_score,
    content_structure_score,
    content_volume_score,
    competitive_edge_score,
    keyword_coverage_score,
    keyword_density_score,
    score_category,
)


def _full_features(**overrides) -> dict:
    features = {
        "word_count": 800.0,
        "avg_sentence_length": 18.0,
        "paragraph_count": 8.0,
        "flesch_kincaid_grade": 8.0,
        "keyword_coverage": 0.5,
        "keyword_density": 0.025,
        "keyword_relevance": {"dashcam": 0.5},
        "topical_fit_score": 0.5,
        "statistical_evidence": 0.5,
        "authority_citation": 0.5,
        "faq_content": 0.5,
        "query_content_alignment": 0.5,
        "competitor_word_count_ratio": 0.5,
        "competitor_keyword_density_ratio": 0.5,
    }
    features.update(overrides)
    return features


def test_content_volume_score_is_half_at_the_center():
    assert content_volume_score(800.0) == pytest.approx(0.5, abs=1e-6)


def test_content_volume_score_increases_with_more_words():
    assert content_volume_score(1600.0) > content_volume_score(800.0) > content_volume_score(0.0)


def test_keyword_density_score_peaks_at_two_point_five_percent():
    peak = keyword_density_score(0.025)
    assert peak == pytest.approx(1.0)
    assert keyword_density_score(0.0) == pytest.approx(0.0)
    assert keyword_density_score(0.0125) < peak


def test_keyword_density_score_penalizes_stuffing_past_five_percent():
    at_threshold = keyword_density_score(0.05)
    stuffed = keyword_density_score(0.15)
    assert stuffed < at_threshold
    assert stuffed >= 0.0


def test_keyword_coverage_score_combines_coverage_and_tfidf_relevance():
    score = keyword_coverage_score(1.0, {"dashcam": 1.0, "warranty": 1.0})
    assert score == pytest.approx(1.0)

    score_zero = keyword_coverage_score(0.0, {"dashcam": 0.0})
    assert score_zero == pytest.approx(0.0)


def test_content_structure_score_rewards_ideal_values():
    ideal = content_structure_score(18.0, 8.0, 8.0, 1.0, 1.0, 1.0)
    poor = content_structure_score(2.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert ideal > poor
    assert 0.0 <= ideal <= 1.0
    assert 0.0 <= poor <= 1.0


def test_competitive_edge_score_averages_its_four_inputs():
    score = competitive_edge_score(1.0, 1.0, 1.0, 1.0)
    assert score == pytest.approx(1.0)
    score_zero = competitive_edge_score(0.0, 0.0, 0.0, 0.0)
    assert score_zero == pytest.approx(0.0)


def test_compute_geo_score_returns_value_in_valid_range():
    score = compute_geo_score(_full_features())
    assert 0.0 <= score <= 100.0


def test_compute_geo_score_rewards_stronger_features():
    weak = compute_geo_score(_full_features(word_count=0.0, keyword_coverage=0.0, keyword_density=0.0))
    strong = compute_geo_score(
        _full_features(
            word_count=1600.0,
            keyword_coverage=1.0,
            keyword_relevance={"dashcam": 1.0},
            topical_fit_score=1.0,
            query_content_alignment=1.0,
        )
    )
    assert strong > weak


def test_score_category_thresholds():
    assert score_category(85) == "Excellent"
    assert score_category(70) == "Good"
    assert score_category(55) == "Average"
    assert score_category(40) == "Below Average"
    assert score_category(10) == "Poor"
    assert score_category(80) == "Excellent"
    assert score_category(79.9) == "Good"


def test_ai_visibility_estimate_is_on_a_0_to_10_scale():
    estimate = ai_visibility_estimate(_full_features())
    assert 0.0 <= estimate <= 10.0
