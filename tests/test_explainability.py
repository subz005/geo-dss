import numpy as np

from pipeline.explainability import explain_score


class _FakeModel:
    coef_ = np.array([[2.0, -1.0, 0.5]])


def test_explain_score_computes_coefficient_times_value_contribution():
    feature_vector = np.array([3.0, 4.0, 1.0])
    feature_names = ["word_count", "keyword_density", "faq_content"]
    artifact = {"model": _FakeModel()}

    result = explain_score(feature_vector, feature_names, artifact)

    contributions_by_name = {r["feature"]: r["contribution"] for r in result}
    assert contributions_by_name["word_count"] == 6.0
    assert contributions_by_name["keyword_density"] == -4.0
    assert contributions_by_name["faq_content"] == 0.5


def test_explain_score_sorts_by_absolute_contribution_descending():
    feature_vector = np.array([1.0, 4.0, 1.0])
    feature_names = ["word_count", "keyword_density", "faq_content"]
    artifact = {"model": _FakeModel()}

    result = explain_score(feature_vector, feature_names, artifact)

    assert [r["feature"] for r in result] == ["keyword_density", "word_count", "faq_content"]
