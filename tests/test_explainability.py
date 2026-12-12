import pytest

from pipeline.explainability import describe_score_meaning, explain_score
from pipeline.scoring import compute_geo_score


def _full_features(**overrides) -> dict:
    features = {
        "word_count": 400.0,
        "avg_sentence_length": 15.0,
        "paragraph_count": 5.0,
        "flesch_kincaid_grade": 9.0,
        "keyword_coverage": 0.6,
        "keyword_density": 0.02,
        "keyword_relevance": {"dashcam": 0.4},
        "topical_fit_score": 0.6,
        "statistical_evidence": 0.3,
        "authority_citation": 0.2,
        "faq_content": 0.7,
        "query_content_alignment": 0.5,
        "competitor_word_count_ratio": 0.4,
        "competitor_keyword_density_ratio": 0.6,
    }
    features.update(overrides)
    return features


def test_explain_score_returns_one_row_per_component():
    result = explain_score(_full_features())
    names = {r["feature"] for r in result}
    assert names == {
        "content_volume", "keyword_coverage", "keyword_density",
        "content_structure", "competitive_edge",
    }


def test_explain_score_contributions_sum_to_the_geo_score():
    features = _full_features()
    result = explain_score(features)
    total = sum(r["contribution"] for r in result)
    assert total == pytest.approx(compute_geo_score(features))


def test_explain_score_sorts_by_contribution_descending():
    result = explain_score(_full_features())
    contributions = [r["contribution"] for r in result]
    assert contributions == sorted(contributions, reverse=True)


def test_explain_score_rows_have_readable_labels():
    result = explain_score(_full_features())
    labels = {r["label"] for r in result}
    assert "Competitive Edge" in labels


def test_describe_score_meaning_includes_category_text():
    rows = explain_score(_full_features())
    meaning = describe_score_meaning("Poor", rows)
    assert "very unlikely" in meaning


def test_describe_score_meaning_names_weakest_and_strongest_components():
    rows = explain_score(_full_features())
    weakest = min(rows, key=lambda r: r["component_score"])
    strongest = max(rows, key=lambda r: r["component_score"])

    meaning = describe_score_meaning("Average", rows)

    assert weakest["label"] in meaning
    assert strongest["label"] in meaning


def test_describe_score_meaning_handles_empty_rows():
    meaning = describe_score_meaning("Good", [])
    assert "fairly often" in meaning
