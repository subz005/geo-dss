import numpy as np


def explain_score(feature_vector: np.ndarray, feature_names: list[str], artifact: dict) -> list[dict]:
    model = artifact["model"]
    coefficients = model.coef_[0]

    contributions = []
    for name, coef, value in zip(feature_names, coefficients, feature_vector):
        contributions.append(
            {
                "feature": name,
                "value": float(value),
                "coefficient": float(coef),
                "contribution": float(coef * value),
            }
        )

    contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
    return contributions
