# tests/test_scoring_chain_integration.py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.assemble import MODEL_FEATURE_NAMES
from pipeline.explainability import explain_score
from pipeline.rescore import rescore_with_overrides
from pipeline.scoring import compute_geo_score
from pipeline.uplift import rank_recommendations_by_uplift


def _train_real_artifact():
    rng = np.random.default_rng(11)
    n = 100
    X = rng.normal(loc=0.0, scale=1.0, size=(n, len(MODEL_FEATURE_NAMES)))
    X[:, 0] = rng.uniform(0, 800, n)  # word_count on a realistic large scale
    true_logit = 2.0 * X[:, 8] + 1.5 * X[:, 11] - 1.0  # topical_fit_score, faq_content
    probability = 1 / (1 + np.exp(-true_logit))
    y = (rng.uniform(0, 1, n) < probability).astype(int)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, y)

    return {"model": model, "feature_names": list(MODEL_FEATURE_NAMES)}


def test_full_chain_produces_a_score_and_reconciling_explanation():
    artifact = _train_real_artifact()
    features = {name: 0.5 for name in MODEL_FEATURE_NAMES}
    features["word_count"] = 300.0

    feature_vector = np.array([features[name] for name in MODEL_FEATURE_NAMES])
    score = compute_geo_score(feature_vector, artifact=artifact)
    assert 0.0 <= score <= 100.0

    explanation = explain_score(feature_vector, artifact=artifact)
    baseline = next(r for r in explanation if r["feature"] == "baseline")
    feature_rows = [r for r in explanation if r["feature"] != "baseline"]
    total_logit = baseline["contribution"] + sum(r["contribution"] for r in feature_rows)

    real_classifier = artifact["model"][-1]
    real_scaler = artifact["model"][0]
    expected_logit = real_classifier.decision_function(
        real_scaler.transform(feature_vector.reshape(1, -1))
    )[0]

    assert np.isclose(total_logit, expected_logit)


def test_full_chain_rescore_and_uplift_agree_on_direction():
    artifact = _train_real_artifact()
    features = {name: 0.2 for name in MODEL_FEATURE_NAMES}
    features["word_count"] = 100.0

    base_score = rescore_with_overrides(features, {}, artifact=artifact)
    improved_score = rescore_with_overrides(
        features, {"faq_content": 1.0, "topical_fit_score": 1.0}, artifact=artifact
    )
    assert improved_score > base_score

    recommendations = [{"action": "Add FAQ section", "target_feature": "faq_content"}]
    ranked = rank_recommendations_by_uplift(recommendations, features, artifact=artifact)
    assert ranked[0]["estimated_uplift"] > 0
