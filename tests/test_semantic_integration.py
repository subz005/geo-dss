import pytest

from pipeline.semantic import query_content_alignment

pytestmark = pytest.mark.integration


def test_real_model_aligns_matching_query_higher_than_unrelated_query():
    page_text = "We sell affordable dashcams with excellent night vision recording."

    dashcam_result = query_content_alignment(["best dashcam for night driving"], page_text)
    unrelated_result = query_content_alignment(["gourmet coffee beans"], page_text)

    assert dashcam_result["query_content_alignment"] > unrelated_result["query_content_alignment"]
