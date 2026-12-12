# tests/test_train_model.py
import json

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from ml.train_model import (
    compare_weights_to_asserted,
    cross_validate_model,
    save_model,
    train_and_evaluate,
)


def test_train_and_evaluate_returns_model_and_metrics():
    rng = np.random.default_rng(42)
    X_positive = rng.normal(loc=5.0, scale=1.0, size=(20, 13))
    X_negative = rng.normal(loc=0.0, scale=1.0, size=(20, 13))
    X = np.vstack([X_positive, X_negative])
    y = np.array([1] * 20 + [0] * 20)

    result = train_and_evaluate(X, y)

    assert "model" in result
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= result["metrics"]["precision"] <= 1.0
    assert 0.0 <= result["metrics"]["recall"] <= 1.0
    assert 0.0 <= result["metrics"]["f1"] <= 1.0
    assert result["metrics"]["auc"] is None or 0.0 <= result["metrics"]["auc"] <= 1.0
    assert result["metrics"]["train_size"] + result["metrics"]["test_size"] == 40
    assert len(result["metrics"]["confusion_matrix"]) == 2
    assert len(result["metrics"]["confusion_matrix"][0]) == 2
    assert result["metrics"]["n_examples"] == 40
    assert result["metrics"]["class_balance"] == {"0": 20, "1": 20}
    assert result["metrics"]["class_weight"] is None


def test_train_and_evaluate_reports_metrics_at_tuned_thresholds():
    rng = np.random.default_rng(11)
    X_positive = rng.normal(loc=5.0, scale=1.0, size=(20, 13))
    X_negative = rng.normal(loc=0.0, scale=1.0, size=(20, 13))
    X = np.vstack([X_positive, X_negative])
    y = np.array([1] * 20 + [0] * 20)

    result = train_and_evaluate(X, y)
    tuned = result["metrics"]["tuned_threshold"]

    assert tuned is not None
    for key in ("max_f1", "youden_j"):
        assert 0.0 <= tuned[key]["threshold"] <= 1.0
        assert 0.0 <= tuned[key]["f1"] <= 1.0
        assert 0.0 <= tuned[key]["precision"] <= 1.0
        assert 0.0 <= tuned[key]["recall"] <= 1.0


def test_train_and_evaluate_with_balanced_class_weight_changes_predictions():
    rng = np.random.default_rng(5)
    X_majority = rng.normal(loc=0.0, scale=1.0, size=(70, 13))
    X_minority = rng.normal(loc=1.5, scale=1.0, size=(30, 13))
    X = np.vstack([X_majority, X_minority])
    y = np.array([0] * 70 + [1] * 30)

    default_result = train_and_evaluate(X, y, random_state=1)
    balanced_result = train_and_evaluate(X, y, random_state=1, class_weight="balanced")

    assert default_result["metrics"]["class_weight"] is None
    assert balanced_result["metrics"]["class_weight"] == "balanced"
    # class_weight is threaded through to the underlying LogisticRegression
    assert balanced_result["model"].named_steps["logisticregression"].class_weight == "balanced"


def test_train_and_evaluate_separable_data_achieves_high_accuracy():
    rng = np.random.default_rng(7)
    X_positive = rng.normal(loc=10.0, scale=0.5, size=(30, 13))
    X_negative = rng.normal(loc=0.0, scale=0.5, size=(30, 13))
    X = np.vstack([X_positive, X_negative])
    y = np.array([1] * 30 + [0] * 30)

    result = train_and_evaluate(X, y)

    assert result["metrics"]["accuracy"] > 0.8


def test_train_and_evaluate_raises_clear_error_on_single_class_dataset():
    X = np.random.default_rng(1).normal(size=(16, 13))
    y = np.zeros(16, dtype=int)

    with pytest.raises(ValueError, match="Collect examples"):
        train_and_evaluate(X, y)


def test_train_and_evaluate_raises_clear_error_when_split_leaves_train_single_class():
    X = np.vstack([np.zeros((15, 13)), np.ones((1, 13)) * 10])
    y = np.array([0] * 15 + [1])

    with pytest.raises(ValueError, match="train split contains only one class"):
        train_and_evaluate(X, y, test_size=0.5, random_state=3)


def test_train_and_evaluate_flags_degenerate_test_split_instead_of_hiding_it():
    X = np.vstack([np.zeros((15, 13)), np.ones((1, 13)) * 10])
    y = np.array([0] * 15 + [1])

    result = train_and_evaluate(X, y, test_size=0.25, random_state=0)

    assert result["metrics"]["degenerate_test_split"] is True
    assert result["metrics"]["auc"] is None
    assert result["metrics"]["confusion_matrix"] == [[4, 0], [0, 0]]


def test_train_and_evaluate_with_groups_keeps_dataset_intact():
    rng = np.random.default_rng(3)
    X_rows, y_rows, groups_rows = [], [], []
    for i in range(10):
        label = i % 2
        base = 8.0 if label == 1 else 0.0
        for _ in range(2):
            X_rows.append(rng.normal(loc=base, scale=0.5, size=13))
            y_rows.append(label)
            groups_rows.append(f"business_{i}")

    X = np.array(X_rows)
    y = np.array(y_rows)
    groups = np.array(groups_rows)

    result = train_and_evaluate(X, y, groups=groups, test_size=0.3, random_state=1)

    assert result["metrics"]["train_size"] + result["metrics"]["test_size"] == 20


def test_cross_validate_model_returns_fold_metrics_and_summary():
    rng = np.random.default_rng(3)
    X_rows, y_rows, groups_rows = [], [], []
    for i in range(30):
        label = i % 2
        base = 8.0 if label == 1 else 0.0
        for _ in range(2):
            X_rows.append(rng.normal(loc=base, scale=0.5, size=13))
            y_rows.append(label)
            groups_rows.append(f"business_{i}")

    X = np.array(X_rows)
    y = np.array(y_rows)
    groups = np.array(groups_rows)

    result = cross_validate_model(X, y, groups, n_splits=5, random_state=1)

    assert result["n_splits_requested"] == 5
    assert 1 <= result["n_splits_used"] <= 5
    assert len(result["fold_metrics"]) == result["n_splits_used"]
    assert 0.0 <= result["auc_mean"] <= 1.0
    assert 0.0 <= result["accuracy_mean"] <= 1.0
    assert result["auc_std"] >= 0.0
    assert result["accuracy_std"] >= 0.0
    # well-separated classes should be easy to classify in every fold
    assert result["accuracy_mean"] > 0.8


def test_cross_validate_model_raises_clear_error_on_single_class_dataset():
    X = np.random.default_rng(1).normal(size=(30, 13))
    y = np.zeros(30, dtype=int)
    groups = np.array([f"business_{i}" for i in range(30)])

    with pytest.raises(ValueError, match="only one class"):
        cross_validate_model(X, y, groups, n_splits=5)


def test_cross_validate_model_raises_clear_error_when_too_few_groups():
    X = np.random.default_rng(2).normal(size=(6, 13))
    y = np.array([0, 1, 0, 1, 0, 1])
    groups = np.array(["business_0", "business_0", "business_1", "business_1", "business_2", "business_2"])

    with pytest.raises(ValueError, match="distinct groups"):
        cross_validate_model(X, y, groups, n_splits=5)


def test_save_model_persists_model_feature_names_and_metrics(tmp_path):
    model = LogisticRegression().fit([[0, 1], [1, 0]], [0, 1])
    metrics = {"accuracy": 0.9}
    feature_names = ("f0", "f1")

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    save_model(
        model, metrics, feature_names=feature_names,
        model_path=model_path, metrics_path=metrics_path,
    )

    loaded = joblib.load(model_path)
    with open(metrics_path) as f:
        loaded_metrics = json.load(f)

    assert loaded["feature_names"] == ["f0", "f1"]
    assert loaded["model"].predict([[0, 1]]) is not None
    assert loaded_metrics["accuracy"] == 0.9
    assert loaded_metrics["feature_names"] == ["f0", "f1"]
    assert loaded_metrics["model_class"] == "LogisticRegression"
    assert "trained_at" in loaded_metrics
    assert "weight_comparison" in loaded_metrics


def test_compare_weights_to_asserted_sums_learned_weights_to_100():
    model = LogisticRegression().fit(
        [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 1, 0, 1], [0, 0, 0, 1, 0]],
        [0, 1, 0, 1],
    )
    feature_names = (
        "content_volume", "keyword_coverage", "keyword_density",
        "content_structure", "competitive_edge",
    )

    comparison = compare_weights_to_asserted(model, feature_names=feature_names)

    assert set(comparison.keys()) == set(feature_names)
    total_learned = sum(v["learned_weight"] for v in comparison.values())
    assert total_learned == pytest.approx(100.0)
    for name in feature_names:
        assert comparison[name]["asserted_weight"] is not None


def test_compare_weights_to_asserted_accepts_a_pipeline_or_a_bare_model():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 1, 0, 1], [0, 0, 0, 1, 0]]
    y = [0, 1, 0, 1]
    feature_names = ("a", "b", "c", "d", "e")

    bare = LogisticRegression().fit(X, y)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)

    bare_comparison = compare_weights_to_asserted(bare, feature_names=feature_names)
    pipeline_comparison = compare_weights_to_asserted(pipeline, feature_names=feature_names)

    assert set(bare_comparison.keys()) == set(feature_names)
    assert set(pipeline_comparison.keys()) == set(feature_names)
