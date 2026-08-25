import pytest

from pipeline.zeroshot import classify_geo_signals

pytestmark = pytest.mark.integration


def test_real_model_scores_faq_text_in_valid_range():
    faq_text = (
        "Frequently Asked Questions. Q: What is your return policy? "
        "A: We offer 30-day returns. Q: Do you ship internationally? "
        "A: Yes, worldwide shipping is available."
    )
    result = classify_geo_signals(faq_text)

    assert 0.0 <= result["faq_content"] <= 1.0
