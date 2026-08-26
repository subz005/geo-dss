from reports.pdf_report import generate_pdf_report, sanitize_llm_text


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
