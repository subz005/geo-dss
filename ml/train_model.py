# ml/train_model.py
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.assemble import MODEL_FEATURE_NAMES
from pipeline.scoring import WEIGHTS as ASSERTED_WEIGHTS

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "training_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.joblib"
METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "training_metrics.json"
FEATURE_COUNT = len(MODEL_FEATURE_NAMES)


def load_dataset(path: Path = DATASET_PATH) -> tuple:
    features = []
    labels = []
    groups = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features.append([float(row[f"feature_{i}"]) for i in range(FEATURE_COUNT)])
            labels.append(int(row["label"]))
            groups.append(row["business_name"])

    return np.array(features), np.array(labels), np.array(groups)


def _metrics_at_threshold(y_test: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }


def _best_f1_threshold(y_test: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.unique(probabilities)
    return float(max(
        candidates,
        key=lambda t: f1_score(y_test, (probabilities >= t).astype(int), zero_division=0),
    ))


def _best_youden_threshold(y_test: np.ndarray, probabilities: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    best_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[best_idx])


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    class_weight: str | dict | None = None,
) -> dict:
    class_counts = Counter(y.tolist())
    if len(class_counts) < 2:
        raise ValueError(
            f"Cannot train: dataset has only one class (label={list(class_counts)[0]}). "
            "Collect examples with both positive and negative labels before training."
        )

    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
    else:
        min_class_count = min(class_counts.values())
        stratify = y if min_class_count >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )

    if len(set(y_train.tolist())) < 2:
        raise ValueError(
            "Cannot train: the train split contains only one class after splitting. "
            "Collect more examples, or use a larger test_size / different random_state."
        )

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=class_weight))
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    test_class_count = len(set(y_test.tolist()))
    if test_class_count > 1:
        probabilities = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
        tuned_threshold = {
            "max_f1": _metrics_at_threshold(y_test, probabilities, _best_f1_threshold(y_test, probabilities)),
            "youden_j": _metrics_at_threshold(y_test, probabilities, _best_youden_threshold(y_test, probabilities)),
        }
    else:
        auc = None
        tuned_threshold = None

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "tuned_threshold": tuned_threshold,
        "confusion_matrix": matrix,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "n_examples": len(X),
        "class_balance": {str(label): int(count) for label, count in class_counts.items()},
        "class_weight": class_weight,
        "degenerate_test_split": test_class_count < 2,
    }

    return {"model": model, "metrics": metrics}


def cross_validate_model(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """Grouped, stratified k-fold cross-validation, reporting AUC and
    accuracy averaged across folds (mean +/- std) instead of a single
    train/test split's point estimate.

    train_and_evaluate() reports one GroupShuffleSplit's result, which on a
    small dataset is one lucky-or-unlucky draw with no sense of how much
    that number would move under a different split. This function answers
    exactly that question using the same collected dataset -- no new data
    collection or API calls required -- and is purely additive: it does not
    change train_and_evaluate(), save_model(), or the single deployed model
    those produce, matching this module's existing "report a comparison,
    don't change the live scorer" approach in compare_weights_to_asserted().

    Folds where the stratified-group split still leaves a train or test
    portion with only one class are skipped rather than allowed to crash the
    whole run (StratifiedGroupKFold approximates stratification under the
    grouping constraint, so on a small enough dataset a degenerate fold is
    possible) -- n_splits_used reports how many of n_splits were actually
    usable, so this is visible rather than silently hidden.
    """
    class_counts = Counter(y.tolist())
    if len(class_counts) < 2:
        raise ValueError(
            f"Cannot cross-validate: dataset has only one class (label={list(class_counts)[0]})."
        )
    n_groups = len(set(groups.tolist()))
    if n_groups < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct groups for {n_splits}-fold cross-validation, "
            f"got {n_groups}."
        )

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics = []
    for train_idx, test_idx in splitter.split(X, y, groups=groups):
        y_train, y_test = y[train_idx], y[test_idx]
        if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
            continue

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(X[train_idx], y_train)
        predictions = model.predict(X[test_idx])
        probabilities = model.predict_proba(X[test_idx])[:, 1]

        fold_metrics.append({
            "accuracy": accuracy_score(y_test, predictions),
            "auc": roc_auc_score(y_test, probabilities),
            "test_size": int(len(test_idx)),
        })

    if not fold_metrics:
        raise ValueError(
            f"Every one of {n_splits} folds left a single-class train or test split; "
            "cannot cross-validate with this data/n_splits."
        )

    aucs = [m["auc"] for m in fold_metrics]
    accuracies = [m["accuracy"] for m in fold_metrics]
    return {
        "n_splits_requested": n_splits,
        "n_splits_used": len(fold_metrics),
        "fold_metrics": fold_metrics,
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
    }


def compare_weights_to_asserted(
    model, feature_names: tuple = MODEL_FEATURE_NAMES, asserted_weights: dict = ASSERTED_WEIGHTS
) -> dict:
    """Compares this trained model's learned feature importances against the
    hand-asserted weights the live GEO Score formula actually uses (see
    pipeline.scoring) — this is the validation study itself: does the data
    support the paper-cited weighting, or would a data-driven model weight
    the same five components differently? The live scorer is not changed by
    this in any way; it stays exactly as it was, per the transparency/
    auditability rationale in the Investigation Report — this is purely a
    reported comparison.

    LogisticRegression's coefficients are on the standardized-feature scale
    (the pipeline includes a StandardScaler) and can be negative, so they're
    converted to a percentage-of-total-magnitude to sit on the same 0-100
    scale as the asserted weights.

    Accepts either the full make_pipeline(StandardScaler(), LogisticRegression())
    this module trains, or a bare LogisticRegression, so callers/tests that
    only care about the classifier itself don't need to build a full pipeline.
    """
    logistic_regression = model.named_steps["logisticregression"] if hasattr(model, "named_steps") else model
    coefficients = logistic_regression.coef_[0]
    total_magnitude = sum(abs(c) for c in coefficients) or 1.0

    comparison = {}
    for name, coefficient in zip(feature_names, coefficients):
        learned_weight = abs(coefficient) / total_magnitude * 100
        comparison[name] = {
            "asserted_weight": asserted_weights.get(name),
            "learned_weight": learned_weight,
            "learned_coefficient": float(coefficient),
        }
    return comparison


def save_model(
    model,
    metrics: dict,
    feature_names: tuple = MODEL_FEATURE_NAMES,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": list(feature_names)}, model_path)

    full_metrics = {
        **metrics,
        "model_class": type(model).__name__,
        "feature_names": list(feature_names),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "weight_comparison": compare_weights_to_asserted(model, feature_names),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)
