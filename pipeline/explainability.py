# pipeline/explainability.py
import numpy as np


def explain_score(
    feature_vector: np.ndarray,
    feature_names: list[str] | None = None,
    artifact: dict | None = None,
) -> list[dict]:
    from pipeline.scoring import load_model_artifact

    artifact = artifact if artifact is not None else load_model_artifact()
    feature_names = feature_names if feature_names is not None else artifact["feature_names"]

    if len(feature_names) != len(feature_vector):
        raise ValueError(
            f"feature_names length ({len(feature_names)}) does not match "
            f"feature_vector length ({len(feature_vector)})"
        )

    model = artifact["model"]
    scaler = model[0]
    classifier = model[-1]

    standardized_vector = scaler.transform(np.asarray(feature_vector, dtype=float).reshape(1, -1))[0]
    coefficients = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])

    contributions = []
    for name, coef, value, standardized_value in zip(
        feature_names, coefficients, feature_vector, standardized_vector
    ):
        contributions.append(
            {
                "feature": name,
                "value": float(value),
                "coefficient": float(coef),
                # Contribution is in log-odds units (coefficient x standardized
                # feature value), not GEO-score points. It reconciles with the
                # model's logit via: baseline["contribution"] + sum of these
                # contributions == model's decision_function output. Do not
                # compare this number directly to estimated_uplift (pipeline.uplift),
                # which is in 0-100 GEO-score points.
                "contribution": float(coef * standardized_value),
            }
        )

    contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)

    baseline = {
        "feature": "baseline",
        "value": None,
        "coefficient": None,
        "contribution": intercept,
    }

    return [baseline] + contributions
