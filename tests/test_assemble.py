import numpy as np

from pipeline.assemble import MODEL_FEATURE_NAMES, build_feature_vector, to_model_vector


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
    }
    assert expected_keys.issubset(result.keys())
    assert 0.0 <= result["topical_fit_score"] <= 1.0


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


def test_to_model_vector_returns_fixed_order_array():
    business_text = "We sell affordable dashcams with great night vision."
    competitor_texts = ["Rival dashcams with average night vision quality."]

    features = build_feature_vector(
        business_text=business_text,
        competitor_texts=competitor_texts,
        keywords=["dashcam"],
        queries=["best dashcam"],
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
    )

    vector = to_model_vector(features)

    assert vector.shape == (len(MODEL_FEATURE_NAMES),)
    assert vector[0] == features["word_count"]
    assert vector[-1] == features["query_content_alignment"]
