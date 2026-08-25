from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.joblib"


@lru_cache(maxsize=1)
def _load_model_artifact(model_path: Path = MODEL_PATH) -> dict:
    return joblib.load(model_path)


def compute_geo_score(feature_vector: np.ndarray, artifact: dict | None = None) -> float:
    artifact = artifact if artifact is not None else _load_model_artifact()
    model = artifact["model"]
    probability = model.predict_proba(feature_vector.reshape(1, -1))[0][1]
    return float(probability * 100)
