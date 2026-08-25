import numpy as np

from pipeline.uplift import rank_recommendations_by_uplift


class _FakeModel:
    def predict_proba(self, X):
        total = X.sum()
        probability = min(max(total / 1000.0, 0.0), 1.0)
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


def test_rank_recommendations_by_uplift_orders_by_estimated_score_impact():
    artifact = {"model": _FakeModel()}
    features = _base_features()
    recommendations = [
        {"action": "Add FAQ section", "target_feature": "faq_content"},
        {"action": "Add more content", "target_feature": "word_count"},
    ]

    ranked = rank_recommendations_by_uplift(recommendations, features, artifact=artifact)

    assert ranked[0]["action"] == "Add more content"
    assert ranked[0]["estimated_uplift"] > ranked[1]["estimated_uplift"]
    assert all("estimated_uplift" in r for r in ranked)


def test_rank_recommendations_by_uplift_handles_unknown_target_feature_gracefully():
    artifact = {"model": _FakeModel()}
    features = _base_features()
    recommendations = [{"action": "Improve vibes", "target_feature": "brand_vibes"}]

    ranked = rank_recommendations_by_uplift(recommendations, features, artifact=artifact)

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
