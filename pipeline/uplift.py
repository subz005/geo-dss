from pipeline.rescore import rescore_with_overrides

DEFAULT_FEATURE_IMPROVEMENTS = {
    "word_count": lambda current: current + 300,
    "paragraph_count": lambda current: current + 3,
    "avg_sentence_length": lambda current: max(current - 3, 5.0),
    "flesch_kincaid_grade": lambda current: max(current - 2, 6.0),
    "keyword_coverage": lambda current: min(current + 0.25, 1.0),
    "keyword_density": lambda current: min(current + 0.01, 0.05),
    "topical_fit_score": lambda current: min(current + 0.15, 1.0),
    "statistical_evidence": lambda current: min(current + 0.3, 1.0),
    "authority_citation": lambda current: min(current + 0.3, 1.0),
    "faq_content": lambda current: min(current + 0.5, 1.0),
    "query_content_alignment": lambda current: min(current + 0.15, 1.0),
}


def rank_recommendations_by_uplift(
    recommendations: list[dict], features: dict, artifact: dict | None = None
) -> list[dict]:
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
