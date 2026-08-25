# pipeline/uplift.py
from pipeline.rescore import rescore_with_overrides

# Each lambda estimates "what does improving this feature look like" for the What-If
# Simulator and uplift-ranking. Every lambda is a no-op (returns current unchanged)
# when the current value is already at or beyond its target, so a business that's
# already doing well on a feature is never shown a regression disguised as a
# recommendation. "Lower is better" features (avg_sentence_length,
# flesch_kincaid_grade) use min(current, ...) to guarantee the result never exceeds
# current; "higher is better, capped" features use max(current, ...) to guarantee the
# result never falls below current.
DEFAULT_FEATURE_IMPROVEMENTS = {
    "word_count": lambda current: current + 300,
    "paragraph_count": lambda current: current + 3,
    "avg_sentence_length": lambda current: min(current, max(current - 3, 5.0)),
    "flesch_kincaid_grade": lambda current: min(current, max(current - 2, 6.0)),
    "keyword_coverage": lambda current: max(current, min(current + 0.25, 1.0)),
    "keyword_density": lambda current: max(current, min(current + 0.01, 0.05)),
    "topical_fit_score": lambda current: max(current, min(current + 0.15, 1.0)),
    "statistical_evidence": lambda current: max(current, min(current + 0.3, 1.0)),
    "authority_citation": lambda current: max(current, min(current + 0.3, 1.0)),
    "faq_content": lambda current: max(current, min(current + 0.5, 1.0)),
    "query_content_alignment": lambda current: max(current, min(current + 0.15, 1.0)),
}


def rank_recommendations_by_uplift(
    recommendations: list[dict], features: dict, artifact: dict | None = None
) -> list[dict]:
    """Rank recommendations by estimated GEO-score-point impact (0-100 scale).

    Note: this "estimated_uplift" is in GEO-score points, NOT the same unit as
    pipeline.explainability.explain_score's "contribution" (log-odds). Do not
    compare the two numbers directly.
    """
    base_score = rescore_with_overrides(features, {}, artifact=artifact)

    ranked = []
    for rec in recommendations:
        target_feature = rec.get("target_feature")
        improve_fn = DEFAULT_FEATURE_IMPROVEMENTS.get(target_feature)
        if improve_fn is None:
            estimated_uplift = 0.0
        else:
            current_value = features.get(target_feature, 0.0)
            override = {target_feature: improve_fn(current_value)}
            new_score = rescore_with_overrides(features, override, artifact=artifact)
            estimated_uplift = new_score - base_score

        ranked.append({**rec, "estimated_uplift": estimated_uplift})

    ranked.sort(key=lambda r: r["estimated_uplift"], reverse=True)
    return ranked
