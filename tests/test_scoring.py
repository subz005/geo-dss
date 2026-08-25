import numpy as np

from pipeline.scoring import compute_geo_score


class _FakeModel:
    def predict_proba(self, X):
        return np.array([[0.35, 0.65]])


def test_compute_geo_score_scales_probability_to_0_100():
    artifact = {"model": _FakeModel(), "feature_names": ["f0"] * 13}
    feature_vector = np.zeros(13)

    score = compute_geo_score(feature_vector, artifact=artifact)

    assert score == 65.0


def test_compute_geo_score_returns_value_in_valid_range():
    artifact = {"model": _FakeModel(), "feature_names": ["f0"] * 13}
    feature_vector = np.ones(13)

    score = compute_geo_score(feature_vector, artifact=artifact)

    assert 0.0 <= score <= 100.0
