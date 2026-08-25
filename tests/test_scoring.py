import numpy as np
import pytest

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


def test_compute_geo_score_accepts_a_plain_list():
    artifact = {"model": _FakeModel(), "feature_names": ["f0"] * 13}

    score = compute_geo_score([0.0] * 13, artifact=artifact)

    assert score == 65.0


def test_load_model_artifact_raises_clear_error_when_file_missing(tmp_path):
    from pipeline.scoring import load_model_artifact

    missing_path = tmp_path / "does_not_exist.joblib"

    with pytest.raises(FileNotFoundError, match="run_training.py"):
        load_model_artifact(missing_path)
