import json

from pipeline.gemini_client import QuotaExhaustedError
from pipeline.qualitative import generate_qualitative_analysis


SAMPLE_FEATURES = {
    "word_count": 450,
    "paragraph_count": 6,
    "avg_sentence_length": 14.2,
    "flesch_kincaid_grade": 8.5,
    "keyword_coverage": 0.75,
    "keyword_density": 0.023,
    "topical_fit_score": 0.62,
    "statistical_evidence": 0.4,
    "authority_citation": 0.3,
    "faq_content": 0.1,
    "query_content_alignment": 0.55,
}


def test_generate_qualitative_analysis_parses_valid_json_response():
    fake_response = (
        '{"visibility_explanation": "Solid but could improve FAQ coverage.", '
        '"recommendations": [{"action": "Add an FAQ section", "target_feature": "faq_content"}], '
        '"content_suggestions": {"rewritten_description": "A better description.", '
        '"blog_post_ideas": ["5 Tips for Dashcams"], '
        '"faq_pairs": [{"question": "What is the warranty?", "answer": "2 years."}]}}'
    )

    def fake_generate(prompt):
        return fake_response

    result = generate_qualitative_analysis("Acme Cams", SAMPLE_FEATURES, 62.0, generate_fn=fake_generate)

    assert result["visibility_explanation"] == "Solid but could improve FAQ coverage."
    assert len(result["recommendations"]) == 1
    assert result["recommendations"][0]["target_feature"] == "faq_content"
    assert result["content_suggestions"]["rewritten_description"] == "A better description."


def test_generate_qualitative_analysis_prompt_includes_feature_summary_and_score():
    captured_prompt = {}

    def fake_generate(prompt):
        captured_prompt["value"] = prompt
        return '{"visibility_explanation": "x", "recommendations": [], "content_suggestions": {}}'

    generate_qualitative_analysis("Acme Cams", SAMPLE_FEATURES, 62.0, generate_fn=fake_generate)

    assert "Acme Cams" in captured_prompt["value"]
    assert "62.0" in captured_prompt["value"]
    assert "450 words" in captured_prompt["value"]


def test_generate_qualitative_analysis_falls_back_gracefully_on_unparseable_response():
    def fake_generate(prompt):
        return "Sorry, I can't help with that."

    result = generate_qualitative_analysis("Acme Cams", SAMPLE_FEATURES, 62.0, generate_fn=fake_generate)

    assert result["visibility_explanation"] is None
    assert result["recommendations"] == []
    assert result["content_suggestions"] is None
    assert result["raw_response"] == "Sorry, I can't help with that."


def test_generate_qualitative_analysis_handles_generation_failure():
    def fake_generate(prompt):
        return None

    result = generate_qualitative_analysis("Acme Cams", SAMPLE_FEATURES, 62.0, generate_fn=fake_generate)

    assert result["visibility_explanation"] is None
    assert result["recommendations"] == []
    assert result["content_suggestions"] is None
    assert result["raw_response"] is None


def test_generate_qualitative_analysis_degrades_gracefully_on_quota_exhausted():
    def fake_generate(prompt):
        raise QuotaExhaustedError("429 RESOURCE_EXHAUSTED")

    result = generate_qualitative_analysis("Acme Cams", SAMPLE_FEATURES, 62.0, generate_fn=fake_generate)

    assert result["visibility_explanation"] is None
    assert result["recommendations"] == []
    assert result["content_suggestions"] is None
    assert result["raw_response"] is None


def test_generate_qualitative_analysis_coerces_null_recommendations_to_empty_list():
    fake_response = (
        '{"visibility_explanation": "ok", "recommendations": null, '
        '"content_suggestions": null}'
    )

    def fake_generate(prompt):
        return fake_response

    result = generate_qualitative_analysis("Acme Cams", SAMPLE_FEATURES, 62.0, generate_fn=fake_generate)

    assert result["recommendations"] == []
    assert result["content_suggestions"] is None


def test_generate_qualitative_analysis_drops_recommendations_with_invalid_target_feature():
    fake_response = (
        '{"visibility_explanation": "ok", '
        '"recommendations": ['
        '{"action": "Add FAQ", "target_feature": "faq_content"}, '
        '{"action": "Improve vibes", "target_feature": "brand_vibes"}'
        '], "content_suggestions": {}}'
    )

    def fake_generate(prompt):
        return fake_response

    result = generate_qualitative_analysis("Acme Cams", SAMPLE_FEATURES, 62.0, generate_fn=fake_generate)

    assert len(result["recommendations"]) == 1
    assert result["recommendations"][0]["target_feature"] == "faq_content"


def test_wrongly_shaped_answers_never_reach_the_report():
    response = json.dumps({
        "visibility_explanation": ["not", "text"],
        "recommendations": [
            {"action": {"do": "this"}, "target_feature": "word_count"},
            {"action": "Add prices.", "target_feature": ["word_count"]},
            {"action": "Add opening hours.", "target_feature": "word_count"},
        ],
        "content_suggestions": {
            "rewritten_description": ["not", "text"],
            "blog_post_ideas": "one idea",
            "faq_pairs": [{"question": "Open late?", "answer": "Until ten."}, {"question": 1, "answer": 2}, "x"],
        },
    })
    result = generate_qualitative_analysis("Acme", SAMPLE_FEATURES, 50.0, generate_fn=lambda prompt: response)

    assert result["visibility_explanation"] is None
    assert [r["action"] for r in result["recommendations"]] == ["Add opening hours."]
    assert result["content_suggestions"] == {
        "rewritten_description": None,
        "blog_post_ideas": [],
        "faq_pairs": [{"question": "Open late?", "answer": "Until ten."}],
    }
