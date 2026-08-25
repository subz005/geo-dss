# ml/train_model.py
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.assemble import MODEL_FEATURE_NAMES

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


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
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

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    test_class_count = len(set(y_test.tolist()))
    if test_class_count > 1:
        probabilities = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
    else:
        auc = None

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()

    metrics = {
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": matrix,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "n_examples": len(X),
        "class_balance": {str(label): int(count) for label, count in class_counts.items()},
        "degenerate_test_split": test_class_count < 2,
    }

    return {"model": model, "metrics": metrics}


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
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)
