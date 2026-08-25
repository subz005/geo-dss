import json

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression

from ml.train_model import train_and_evaluate, save_model


def test_train_and_evaluate_returns_model_and_metrics():
    rng = np.random.default_rng(42)
    X_positive = rng.normal(loc=5.0, scale=1.0, size=(20, 13))
    X_negative = rng.normal(loc=0.0, scale=1.0, size=(20, 13))
    X = np.vstack([X_positive, X_negative])
    y = np.array([1] * 20 + [0] * 20)

    result = train_and_evaluate(X, y)

    assert "model" in result
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert result["metrics"]["auc"] is None or 0.0 <= result["metrics"]["auc"] <= 1.0
    assert result["metrics"]["train_size"] + result["metrics"]["test_size"] == 40
    assert len(result["metrics"]["confusion_matrix"]) == 2


def test_train_and_evaluate_separable_data_achieves_high_accuracy():
    rng = np.random.default_rng(7)
    X_positive = rng.normal(loc=10.0, scale=0.5, size=(30, 13))
    X_negative = rng.normal(loc=0.0, scale=0.5, size=(30, 13))
    X = np.vstack([X_positive, X_negative])
    y = np.array([1] * 30 + [0] * 30)

    result = train_and_evaluate(X, y)

    assert result["metrics"]["accuracy"] > 0.8


def test_save_model_persists_model_and_metrics(tmp_path):
    model = LogisticRegression().fit([[0, 1], [1, 0]], [0, 1])
    metrics = {"accuracy": 0.9}

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    save_model(model, metrics, model_path=model_path, metrics_path=metrics_path)

    loaded_model = joblib.load(model_path)
    with open(metrics_path) as f:
        loaded_metrics = json.load(f)

    assert loaded_metrics == {"accuracy": 0.9}
    assert loaded_model.predict([[0, 1]]) is not None
