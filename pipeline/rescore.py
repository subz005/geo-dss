# pipeline/rescore.py
from pipeline.assemble import to_model_vector
from pipeline.scoring import compute_geo_score


def rescore_with_overrides(features: dict, overrides: dict, artifact: dict | None = None) -> float:
    updated = {**features, **overrides}
    feature_vector = to_model_vector(updated)
    return compute_geo_score(feature_vector, artifact=artifact)
