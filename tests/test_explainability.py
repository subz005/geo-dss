# tests/test_explainability.py
import numpy as np
import pytest

from pipeline.explainability import explain_score


class _FakeScaler:
    def __init__(self, means, scales):
        self.means = np.array(means)
        self.scales = np.array(scales)

    def transform(self, X):
        return (X - self.means) / self.scales


class _FakeClassifier:
    def __init__(self, coefficients, intercept):
        self.coef_ = np.array([coefficients])
        self.intercept_ = np.array([intercept])


class _FakePipeline:
    def __init__(self, scaler, classifier):
        self._steps = [scaler, classifier]

    def __getitem__(self, index):
        return self._steps[index]


def test_explain_score_standardizes_before_computing_contribution():
    scaler = _FakeScaler(means=[2.0, 0.0], scales=[1.0, 2.0])
    classifier = _FakeClassifier(coefficients=[2.0, -1.0], intercept=0.5)
    artifact = {
        "model": _FakePipeline(scaler, classifier),
        "feature_names": ["word_count", "keyword_density"],
    }
    feature_vector = np.array([3.0, 4.0])

    result = explain_score(feature_vector, artifact=artifact)

    contributions_by_name = {r["feature"]: r["contribution"] for r in result}
    # standardized: (3-2)/1=1.0, (4-0)/2=2.0
    assert contributions_by_name["word_count"] == 2.0
    assert contributions_by_name["keyword_density"] == -2.0
    assert contributions_by_name["baseline"] == 0.5


def test_explain_score_uses_artifact_feature_names_by_default():
    scaler = _FakeScaler(means=[0.0], scales=[1.0])
    classifier = _FakeClassifier(coefficients=[1.0], intercept=0.0)
    artifact = {"model": _FakePipeline(scaler, classifier), "feature_names": ["word_count"]}
    feature_vector = np.array([5.0])

    result = explain_score(feature_vector, artifact=artifact)

    names = [r["feature"] for r in result]
    assert "word_count" in names


def test_explain_score_raises_on_feature_names_length_mismatch():
    scaler = _FakeScaler(means=[0.0, 0.0], scales=[1.0, 1.0])
    classifier = _FakeClassifier(coefficients=[1.0, 1.0], intercept=0.0)
    artifact = {"model": _FakePipeline(scaler, classifier), "feature_names": ["a", "b"]}
    feature_vector = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="does not match"):
        explain_score(feature_vector, feature_names=["only_one_name"], artifact=artifact)


def test_explain_score_sorts_by_absolute_contribution_descending_excluding_baseline():
    scaler = _FakeScaler(means=[0.0, 0.0, 0.0], scales=[1.0, 1.0, 1.0])
    classifier = _FakeClassifier(coefficients=[2.0, -1.0, 0.5], intercept=10.0)
    artifact = {
        "model": _FakePipeline(scaler, classifier),
        "feature_names": ["word_count", "keyword_density", "faq_content"],
    }
    feature_vector = np.array([1.0, 4.0, 1.0])

    result = explain_score(feature_vector, artifact=artifact)

    assert result[0]["feature"] == "baseline"
    non_baseline_order = [r["feature"] for r in result[1:]]
    assert non_baseline_order == ["keyword_density", "word_count", "faq_content"]
