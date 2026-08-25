import pytest

from pipeline.zeroshot import classify_geo_signals

pytestmark = pytest.mark.integration


def test_real_model_scores_faq_text_higher_than_non_faq_text():
    faq_text = (
        "Frequently Asked Questions. Q: What is your return policy? "
        "A: We offer 30-day returns. Q: Do you ship internationally? "
        "A: Yes, worldwide shipping is available."
    )
    non_faq_text = (
        "Our company was founded in 2010 and specializes in premium "
        "electronics distribution across Southeast Asia."
    )

    faq_result = classify_geo_signals(faq_text)
    non_faq_result = classify_geo_signals(non_faq_text)

    assert faq_result["faq_content"] > non_faq_result["faq_content"]
