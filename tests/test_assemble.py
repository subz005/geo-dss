import numpy as np

from pipeline.assemble import build_feature_vector


class _FakeClassifier:
    def __call__(self, text, candidate_labels, multi_label=False):
        return {"labels": candidate_labels, "scores": [0.5]}


class _FakeSemanticModel:
    def encode(self, texts):
        return np.ones((len(texts), 2))


def test_build_feature_vector_contains_all_expected_keys():
    business_text = "We sell affordable dashcams with great night vision."
    competitor_texts = ["Rival dashcams with average night vision quality."]

    result = build_feature_vector(
        business_text=business_text,
        competitor_texts=competitor_texts,
        keywords=["dashcam", "warranty"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )

    expected_keys = {
        "word_count", "avg_sentence_length", "paragraph_count",
        "keyword_hits", "total_keyword_hits", "unique_keywords_hit",
        "keyword_density", "keyword_coverage", "flesch_kincaid_grade",
        "topical_fit_score", "keyword_relevance",
        "statistical_evidence", "authority_citation", "faq_content",
        "query_content_alignment", "per_query_best_match",
        "competitor_word_count_ratio", "competitor_keyword_density_ratio",
    }
    assert expected_keys.issubset(result.keys())
    assert 0.0 <= result["topical_fit_score"] <= 1.0
    assert 0.0 <= result["competitor_word_count_ratio"] <= 1.0
    assert 0.0 <= result["competitor_keyword_density_ratio"] <= 1.0


def test_build_feature_vector_handles_none_business_text():
    result = build_feature_vector(
        business_text=None,
        competitor_texts=["Some competitor text about products."],
        keywords=["dashcam"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )
    assert result["word_count"] == 0
    assert result["topical_fit_score"] == 0.0


def test_build_feature_vector_drops_none_competitor_entries():
    result = build_feature_vector(
        business_text="We sell affordable dashcams.",
        competitor_texts=[None, "Rival dashcams with average quality."],
        keywords=["dashcam"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )
    assert 0.0 <= result["topical_fit_score"] <= 1.0


def test_build_feature_vector_handles_empty_stopword_only_corpus():
    result = build_feature_vector(
        business_text="",
        competitor_texts=[],
        keywords=["dashcam"],
        queries=[],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )
    assert result["topical_fit_score"] == 0.0
    assert result["keyword_relevance"] == {"dashcam": 0.0}


def test_competitor_ratio_is_neutral_when_no_competitors_scraped():
    result = build_feature_vector(
        business_text="We sell affordable dashcams with great warranty coverage.",
        competitor_texts=[],
        keywords=["dashcam"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )
    assert result["competitor_word_count_ratio"] == 0.5
    assert result["competitor_keyword_density_ratio"] == 0.5


def test_competitor_ratio_rewards_outperforming_competitor_average():
    result = build_feature_vector(
        business_text="dashcam " * 200,
        competitor_texts=["dashcam " * 20, "dashcam " * 20],
        keywords=["dashcam"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )
    assert result["competitor_word_count_ratio"] == 1.0


def test_competitor_details_pairs_surviving_names_with_their_features():
    result = build_feature_vector(
        business_text="We sell affordable dashcams.",
        competitor_texts=[None, "Rival dashcams with average quality and warranty."],
        keywords=["dashcam"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
        competitor_names=["Failed Scrape Co", "Rival Cams"],
    )

    assert len(result["competitor_details"]) == 1
    assert result["competitor_details"][0]["name"] == "Rival Cams"
    assert result["competitor_details"][0]["word_count"] > 0


def test_competitor_details_empty_when_no_names_given():
    result = build_feature_vector(
        business_text="We sell affordable dashcams.",
        competitor_texts=["Rival dashcams with average quality."],
        keywords=["dashcam"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )

    assert result["competitor_details"][0]["name"] is None
