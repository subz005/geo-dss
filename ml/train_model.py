import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "training_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.joblib"
METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "training_metrics.json"
FEATURE_COUNT = 13


def load_dataset(path: Path = DATASET_PATH) -> tuple:
    features = []
    labels = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features.append([float(row[f"feature_{i}"]) for i in range(FEATURE_COUNT)])
            labels.append(int(row["label"]))

    return np.array(features), np.array(labels)


def train_and_evaluate(X: np.ndarray, y: np.ndarray, test_size: float = 0.25, random_state: int = 42) -> dict:
    stratify = y if len(set(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    if len(set(y_test)) > 1:
        probabilities = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
    else:
        auc = None

    matrix = confusion_matrix(y_test, predictions).tolist()

    metrics = {
        "accuracy": accuracy,
        "auc": auc,
        "confusion_matrix": matrix,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    return {"model": model, "metrics": metrics}


def save_model(
    model, metrics: dict, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
