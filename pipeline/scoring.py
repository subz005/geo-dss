# pipeline/scoring.py
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.joblib"


@lru_cache(maxsize=1)
def load_model_artifact(model_path: Path = MODEL_PATH) -> dict:
    try:
        return joblib.load(model_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"No trained model found at {model_path}. Run "
            "`python scripts/run_data_collection.py` then `python scripts/run_training.py` "
            "first."
        ) from exc


def compute_geo_score(feature_vector, artifact: dict | None = None) -> float:
    artifact = artifact if artifact is not None else load_model_artifact()
    model = artifact["model"]
    vector = np.asarray(feature_vector, dtype=float).reshape(1, -1)
    probability = model.predict_proba(vector)[0][1]
    return float(probability * 100)
