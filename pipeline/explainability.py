# pipeline/explainability.py
"""Decompose the GEO score into its five weighted sub-component contributions.

Because pipeline.scoring.compute_geo_score is a plain weighted sum with fixed,
known weights, the decomposition is exact arithmetic — no post-hoc
interpretability method (e.g. SHAP) is needed: summing every row's
"contribution" reproduces the GEO score exactly.
"""
from pipeline.scoring import WEIGHTS, score_components

COMPONENT_LABELS = {
    "content_volume": "Content Volume",
    "keyword_coverage": "Keyword Coverage",
    "keyword_density": "Keyword Density",
    "content_structure": "Content Structure",
    "competitive_edge": "Competitive Edge",
}

CATEGORY_MEANINGS = {
    "Excellent": (
        "AI assistants are very likely to recommend your business when customers "
        "ask relevant questions. Focus on maintaining this position as competitors "
        "catch up."
    ),
    "Good": (
        "AI assistants recommend your business fairly often, but there is a real "
        "gap versus the top performers in your space."
    ),
    "Average": (
        "Your business shows up in AI recommendations inconsistently. Customers "
        "using AI assistants may not reliably find you over competitors."
    ),
    "Below Average": (
        "AI assistants are unlikely to recommend your business over competitors "
        "in most cases. This represents a meaningful lost-visibility risk."
    ),
    "Poor": (
        "AI assistants are very unlikely to recommend your business right now. "
        "Customers researching via AI assistants will most likely be directed to "
        "competitors instead."
    ),
}


def explain_score(features: dict) -> list[dict]:
    components = score_components(features)

    rows = []
    for name, weight in WEIGHTS.items():
        component_score = components[name]
        rows.append(
            {
                "feature": name,
                "label": COMPONENT_LABELS[name],
                "component_score": component_score,
                "weight": weight,
                # GEO-score points contributed by this component: component_score * weight.
                # Summing every row's contribution reproduces compute_geo_score exactly.
                "contribution": component_score * weight,
            }
        )

    rows.sort(key=lambda r: r["contribution"], reverse=True)
    return rows


def describe_score_meaning(category: str, component_rows: list[dict]) -> str:
    """Plain-language explanation of what the GEO Score means for the business,
    combining the category's general meaning with the specific strongest/
    weakest scoring components from explain_score's output."""
    general = CATEGORY_MEANINGS.get(category, "")
    if not component_rows:
        return general

    weakest = min(component_rows, key=lambda r: r["component_score"])
    strongest = max(component_rows, key=lambda r: r["component_score"])
    detail = (
        f" Your biggest opportunity is {weakest['label']} "
        f"(currently {weakest['component_score']:.0%} of its potential), while "
        f"{strongest['label']} is your current strength "
        f"({strongest['component_score']:.0%})."
    )
    return general + detail
