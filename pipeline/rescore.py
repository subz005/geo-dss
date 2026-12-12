# pipeline/rescore.py
from pipeline.scoring import compute_geo_score


def rescore_with_overrides(features: dict, overrides: dict) -> float:
    updated = {**features, **overrides}
    return compute_geo_score(updated)
