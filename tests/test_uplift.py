from pipeline.uplift import rank_recommendations_by_uplift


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


def test_rank_recommendations_by_uplift_orders_by_estimated_score_impact():
    features = _base_features()
    recommendations = [
        {"action": "Add FAQ section", "target_feature": "faq_content"},
        {"action": "Add more content", "target_feature": "word_count"},
    ]

    ranked = rank_recommendations_by_uplift(recommendations, features)

    assert ranked[0]["action"] == "Add more content"
    assert ranked[0]["estimated_uplift"] > ranked[1]["estimated_uplift"]
    assert all("estimated_uplift" in r for r in ranked)


def test_rank_recommendations_by_uplift_handles_unknown_target_feature_gracefully():
    features = _base_features()
    recommendations = [{"action": "Improve vibes", "target_feature": "brand_vibes"}]

    ranked = rank_recommendations_by_uplift(recommendations, features)

    assert ranked[0]["estimated_uplift"] == 0.0


def test_default_feature_improvements_never_regress_already_good_values():
    from pipeline.uplift import DEFAULT_FEATURE_IMPROVEMENTS

    assert DEFAULT_FEATURE_IMPROVEMENTS["flesch_kincaid_grade"](3.0) == 3.0
    assert DEFAULT_FEATURE_IMPROVEMENTS["avg_sentence_length"](4.0) == 4.0
    assert DEFAULT_FEATURE_IMPROVEMENTS["keyword_density"](0.09) == 0.09


def test_default_feature_improvements_still_improve_typical_values():
    from pipeline.uplift import DEFAULT_FEATURE_IMPROVEMENTS

    assert DEFAULT_FEATURE_IMPROVEMENTS["flesch_kincaid_grade"](10.0) == 8.0
    assert DEFAULT_FEATURE_IMPROVEMENTS["faq_content"](0.0) == 0.5
