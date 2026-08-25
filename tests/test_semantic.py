import numpy as np

from pipeline.semantic import query_content_alignment


class _FakeModel:
    def __init__(self, embedding_map: dict):
        self.embedding_map = embedding_map

    def encode(self, texts):
        return np.array([self.embedding_map[t] for t in texts])


def test_query_content_alignment_picks_best_matching_sentence():
    page_text = "We sell affordable dashcams. Our coffee beans are fresh."
    queries = ["best dashcam"]

    embedding_map = {
        "best dashcam": [1.0, 0.0],
        "We sell affordable dashcams": [1.0, 0.0],
        "Our coffee beans are fresh": [0.0, 1.0],
    }
    fake_model = _FakeModel(embedding_map)

    result = query_content_alignment(queries, page_text, model=fake_model)

    assert result["per_query_best_match"]["best dashcam"]["sentence"] == "We sell affordable dashcams"
    assert result["per_query_best_match"]["best dashcam"]["similarity"] == 1.0
    assert result["query_content_alignment"] == 1.0


def test_query_content_alignment_handles_empty_page_text():
    result = query_content_alignment(["best dashcam"], "", model=_FakeModel({}))

    assert result["query_content_alignment"] == 0.0
    assert result["per_query_best_match"] == {}


def test_query_content_alignment_averages_across_multiple_queries():
    page_text = "We sell affordable dashcams. Our coffee beans are fresh."
    queries = ["best dashcam", "fresh coffee"]

    embedding_map = {
        "best dashcam": [1.0, 0.0],
        "fresh coffee": [0.0, 1.0],
        "We sell affordable dashcams": [1.0, 0.0],
        "Our coffee beans are fresh": [0.0, 1.0],
    }
    fake_model = _FakeModel(embedding_map)

    result = query_content_alignment(queries, page_text, model=fake_model)

    assert result["query_content_alignment"] == 1.0
    assert result["per_query_best_match"]["best dashcam"]["similarity"] == 1.0
    assert result["per_query_best_match"]["fresh coffee"]["similarity"] == 1.0
