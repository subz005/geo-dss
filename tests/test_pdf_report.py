from reportlab.graphics.shapes import Drawing

from reports.pdf_report import (
    _build_bar_chart,
    _safe_labeled_paragraph,
    generate_pdf_report,
    sanitize_llm_text,
)


def test_sanitize_llm_text_converts_markdown_bold_to_xml():
    result = sanitize_llm_text("This is **important** text.")

    assert "<b>important</b>" in result


def test_sanitize_llm_text_escapes_bare_ampersands():
    result = sanitize_llm_text("Sales & Marketing")

    assert "&amp;" in result


def test_sanitize_llm_text_handles_none_and_empty():
    assert sanitize_llm_text(None) == ""
    assert sanitize_llm_text("") == ""


def test_sanitize_llm_text_strips_disallowed_tags():
    result = sanitize_llm_text("Text with <script>alert('x')</script> content")

    assert "<script>" not in result


def test_generate_pdf_report_produces_valid_pdf_bytes():
    report = {
        "business_name": "Acme Cams",
        "sector": "electronics",
        "url": "https://acme.test",
        "geo_score": 62.5,
        "visibility_explanation": "Solid but needs more FAQ content.",
        "recommendations": [{"action": "Add an FAQ section", "estimated_uplift": 8.2}],
        "content_suggestions": {"rewritten_description": "A better description."},
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 0


def test_generate_pdf_report_handles_missing_optional_fields_gracefully():
    report = {"business_name": "Acme Cams", "geo_score": 40.0}

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_sanitize_llm_text_escapes_literal_angle_brackets_without_data_loss():
    result = sanitize_llm_text("Compare A < B and C > D forms")

    assert "&lt;" in result
    assert "&gt;" in result
    assert "< B and C >" not in result
    assert "B and C" in result


def test_generate_pdf_report_does_not_crash_on_crossing_emphasis_markdown():
    report = {
        "business_name": "Acme Cams",
        "geo_score": 50.0,
        "visibility_explanation": "**bold *italic** end*",
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_generate_pdf_report_does_not_crash_on_unpaired_literal_tags():
    report = {
        "business_name": "Acme Cams",
        "geo_score": 50.0,
        "visibility_explanation": "Consider wrapping key terms in <b>bold tags for emphasis",
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_generate_pdf_report_handles_none_valued_geo_score_and_uplift():
    report = {
        "business_name": "Acme Cams",
        "geo_score": None,
        "recommendations": [{"action": "Add FAQ", "estimated_uplift": None}],
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_generate_pdf_report_does_not_crash_on_unsanitized_business_fields():
    report = {
        "business_name": "Bob's <Cameras & Co",
        "sector": "elec<tronics",
        "url": "http://x/<a",
        "geo_score": 50.0,
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


# --- Chart embedding (the previously-missing PDF graphs) -------------------


def test_build_bar_chart_returns_a_drawing_for_valid_data():
    drawing = _build_bar_chart(
        labels=["Competitive Edge", "Content Volume"], values=[15.4, 3.3]
    )

    assert isinstance(drawing, Drawing)


def test_build_bar_chart_uses_the_exact_values_passed_in():
    drawing = _build_bar_chart(labels=["A", "B", "C"], values=[1.0, 2.0, 3.0])

    chart = drawing.contents[0]
    assert list(chart.data[0]) == [1.0, 2.0, 3.0]
    assert chart.categoryAxis.categoryNames == ["A", "B", "C"]


def test_build_bar_chart_returns_none_for_empty_data():
    assert _build_bar_chart(labels=[], values=[]) is None


def test_build_bar_chart_returns_none_for_mismatched_lengths():
    assert _build_bar_chart(labels=["A", "B"], values=[1.0]) is None


def test_generate_pdf_report_embeds_score_breakdown_chart():
    base_report = {"business_name": "Acme Cams", "geo_score": 62.5}
    report_with_chart = {
        **base_report,
        "explanation": [
            {"feature": "content_volume", "label": "Content Volume", "component_score": 0.5, "weight": 20, "contribution": 10.0},
            {"feature": "keyword_coverage", "label": "Keyword Coverage", "component_score": 0.3, "weight": 20, "contribution": 6.0},
        ],
    }

    bare_pdf = generate_pdf_report(base_report)
    chart_pdf = generate_pdf_report(report_with_chart)

    assert chart_pdf.startswith(b"%PDF")
    # A page with an embedded vector chart + table is meaningfully larger
    # than the same report with no score breakdown data at all.
    assert len(chart_pdf) > len(bare_pdf) + 500


def test_generate_pdf_report_embeds_competitor_mentions_chart_and_table():
    report = {
        "business_name": "Acme Cams",
        "geo_score": 62.5,
        "competitor_analysis": [
            {"name": "Acme Cams", "mentions": 3, "word_count": 400, "keyword_density": 0.02,
             "keyword_coverage": 0.5, "reason": "This is your business.", "is_target": True},
            {"name": "Rival Cams", "mentions": 1, "word_count": 900, "keyword_density": 0.03,
             "keyword_coverage": 0.8, "reason": "More content.", "is_target": False},
        ],
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_generate_pdf_report_includes_category_and_ai_visibility_estimate():
    report = {
        "business_name": "Acme Cams",
        "geo_score": 80.0,
        "category": "Excellent",
        "ai_visibility_estimate": 7.5,
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_generate_pdf_report_includes_score_meaning_and_content_suggestions():
    report = {
        "business_name": "Acme Cams",
        "geo_score": 40.0,
        "score_meaning": "Your biggest opportunity is Content Volume.",
        "content_suggestions": {
            "rewritten_description": "A better description.",
            "blog_post_ideas": ["Idea one", "Idea two"],
            "faq_pairs": [{"question": "Do you ship internationally?", "answer": "Yes."}],
        },
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_safe_labeled_paragraph_keeps_the_label_as_real_markup():
    from reportlab.lib.styles import getSampleStyleSheet

    style = getSampleStyleSheet()["Normal"]
    result = _safe_labeled_paragraph("Q:", "Do you ship internationally?", style)

    assert "<b>Q:</b>" in result.text
    assert "&lt;b&gt;" not in result.text


def test_safe_labeled_paragraph_sanitizes_the_dynamic_text():
    from reportlab.lib.styles import getSampleStyleSheet

    style = getSampleStyleSheet()["Normal"]
    result = _safe_labeled_paragraph("Q:", "Ships in <script>alert(1)</script>?", style)

    assert "<script>" not in result.text


# --- Per-query analysis (semantic alignment + AI mention consistency) ------


def test_generate_pdf_report_embeds_per_query_analysis():
    report = {
        "business_name": "Acme Cams",
        "geo_score": 62.5,
        "features": {
            "per_query_best_match": {
                "best dashcam": {"sentence": "Our dashcams have night vision.", "similarity": 0.82},
            }
        },
        "stability_results": [
            {"query": "best dashcam", "sample_count": 3, "mention_count": 2, "consistency_score": 0.67},
        ],
    }

    pdf_bytes = generate_pdf_report(report)

    assert pdf_bytes.startswith(b"%PDF")


def test_generate_pdf_report_omits_per_query_section_when_no_data():
    base_report = {"business_name": "Acme Cams", "geo_score": 62.5}
    report_with_query_data = {
        **base_report,
        "features": {
            "per_query_best_match": {
                "best dashcam": {"sentence": "Our dashcams have night vision.", "similarity": 0.82},
            }
        },
        "stability_results": [
            {"query": "best dashcam", "sample_count": 3, "mention_count": 2, "consistency_score": 0.67},
        ],
    }

    bare_pdf = generate_pdf_report(base_report)
    with_query_pdf = generate_pdf_report(report_with_query_data)

    assert len(with_query_pdf) > len(bare_pdf)


def test_per_query_table_handles_missing_semantic_match_gracefully():
    from reports.pdf_report import _get_styles, _per_query_table

    styles = _get_styles()

    table = _per_query_table(
        per_query_best_match={},
        stability_by_query={"best dashcam": {"sample_count": 3, "mention_count": 1}},
        styles=styles,
    )

    assert table is not None
