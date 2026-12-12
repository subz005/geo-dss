import logging

from pipeline.gemini_client import QuotaExhaustedError, generate_text
from pipeline.json_extract import extract_json
from pipeline.feature_summary import build_feature_summary, SUMMARY_FEATURE_NAMES

logger = logging.getLogger(__name__)


def generate_qualitative_analysis(
    business_name: str,
    features: dict,
    geo_score: float,
    generate_fn=generate_text,
) -> dict:
    feature_summary = build_feature_summary(features)
    valid_feature_names = ", ".join(SUMMARY_FEATURE_NAMES)

    prompt = (
        f"You are a Generative Engine Optimization (GEO) analyst. Business: "
        f"{business_name}. Computed GEO Score: {geo_score:.1f}/100.\n"
        f"Feature analysis: {feature_summary}\n\n"
        "Respond with ONLY a JSON object (no markdown fences, no preamble) with "
        "exactly these keys:\n"
        '"visibility_explanation": a 2-3 sentence explanation of why this business '
        "has this GEO score, grounded in the feature analysis above.\n"
        '"recommendations": a JSON array of 5 to 7 objects, each with "action" and '
        '"target_feature". "action" must be a CONCRETE, SPECIFIC content change a '
        "non-technical business owner could implement directly on their website "
        "today — e.g. exact FAQ questions to add and answer, a specific topic, "
        "product detail, or use-case to write a new paragraph about, a specific "
        "type of statistic, credential, or certification to cite, or specific "
        "keyword phrases to work naturally into existing sentences. Never phrase "
        'it as a bare metric target (do NOT write something like "increase '
        'keyword density to 1.5%" with no content instruction attached) — always '
        "say WHAT to add or change, made specific to this business and its "
        "industry, and justify it with the actual number from the feature "
        'analysis above. For example: "Your page has no FAQ section '
        '(faq_content: 0.10) — add a short FAQ answering the 3 questions this '
        'business’s customers most likely ask, such as [specific, plausible '
        'questions for THIS business], since AI assistants preferentially quote '
        'FAQ-formatted answers." "target_feature" MUST be exactly one of these '
        f"feature names: {valid_feature_names}.\n"
        '"content_suggestions": a JSON object with "rewritten_description" (a '
        'GEO-optimized rewrite of the business description), "blog_post_ideas" (a '
        'JSON array of 2-3 blog post title strings), and "faq_pairs" (a JSON array '
        'of 2-3 objects each with "question" and "answer").'
    )

    try:
        response_text = generate_fn(prompt)
    except QuotaExhaustedError:
        # Degrade the same way a None response already does below, rather
        # than letting this one platform's quota wall crash the whole
        # analysis -- consistent with how stability sampling now treats it
        # (pipeline.stability._sample_or_none).
        logger.warning(
            "Gemini quota exhausted while generating qualitative analysis for "
            "%s; falling back to empty qualitative analysis.",
            business_name,
        )
        response_text = None
    parsed = extract_json(response_text or "")

    if parsed is None or not isinstance(parsed, dict):
        logger.warning(
            "Gemini response for %s could not be parsed as a JSON object; "
            "falling back to empty qualitative analysis.",
            business_name,
        )
        return {
            "visibility_explanation": None,
            "recommendations": [],
            "content_suggestions": None,
            "raw_response": response_text,
        }

    recommendations = parsed.get("recommendations")
    if not isinstance(recommendations, list):
        recommendations = []
    valid_recommendations = [
        rec for rec in recommendations
        if isinstance(rec, dict)
        and rec.get("action")
        and rec.get("target_feature") in SUMMARY_FEATURE_NAMES
    ]

    content_suggestions = parsed.get("content_suggestions")
    if not isinstance(content_suggestions, dict):
        content_suggestions = None

    return {
        "visibility_explanation": parsed.get("visibility_explanation"),
        "recommendations": valid_recommendations,
        "content_suggestions": content_suggestions,
        "raw_response": response_text,
    }
