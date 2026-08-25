import numpy as np

from pipeline.assemble import MODEL_FEATURE_NAMES
from pipeline.scoring import compute_geo_score


def rescore_with_overrides(features: dict, overrides: dict, artifact: dict | None = None) -> float:
    updated = {**features, **overrides}
    feature_vector = np.array([updated[name] for name in MODEL_FEATURE_NAMES], dtype=float)
    return compute_geo_score(feature_vector, artifact=artifact)
