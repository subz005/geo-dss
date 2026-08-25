from pipeline.gemini_client import generate_text
from pipeline.json_extract import extract_json
from pipeline.feature_summary import build_feature_summary


def generate_qualitative_analysis(
    business_name: str,
    features: dict,
    geo_score: float,
    generate_fn=generate_text,
) -> dict:
    feature_summary = build_feature_summary(features)

    prompt = (
        f"You are a Generative Engine Optimization (GEO) analyst. Business: "
        f"{business_name}. Computed GEO Score: {geo_score:.1f}/100.\n"
        f"Feature analysis: {feature_summary}\n\n"
        "Respond with ONLY a JSON object (no markdown fences, no preamble) with "
        "exactly these keys:\n"
        '"visibility_explanation": a 2-3 sentence explanation of why this business '
        "has this GEO score, grounded in the feature analysis above.\n"
        '"recommendations": a JSON array of 5 to 7 objects, each with "action" '
        '(a specific, actionable recommendation) and "target_feature" (the single '
        "feature name from the analysis above that this action would most improve, "
        "e.g. faq_content, keyword_coverage, statistical_evidence, "
        "authority_citation, query_content_alignment).\n"
        '"content_suggestions": a JSON object with "rewritten_description" (a '
        'GEO-optimized rewrite of the business description), "blog_post_ideas" (a '
        'JSON array of 2-3 blog post title strings), and "faq_pairs" (a JSON array '
        'of 2-3 objects each with "question" and "answer").'
    )

    response_text = generate_fn(prompt)
    parsed = extract_json(response_text or "")

    if parsed is None or not isinstance(parsed, dict):
        return {
            "visibility_explanation": None,
            "recommendations": [],
            "content_suggestions": None,
            "raw_response": response_text,
        }

    return {
        "visibility_explanation": parsed.get("visibility_explanation"),
        "recommendations": parsed.get("recommendations", []),
        "content_suggestions": parsed.get("content_suggestions"),
        "raw_response": response_text,
    }
