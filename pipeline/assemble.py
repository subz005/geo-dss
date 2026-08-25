import numpy as np

from pipeline.features import compute_features
from pipeline.tfidf import fit_corpus, keyword_relevance_scores, topical_fit_score
from pipeline.zeroshot import classify_geo_signals
from pipeline.semantic import query_content_alignment

MODEL_FEATURE_NAMES = (
    "word_count",
    "avg_sentence_length",
    "paragraph_count",
    "total_keyword_hits",
    "unique_keywords_hit",
    "keyword_density",
    "keyword_coverage",
    "flesch_kincaid_grade",
    "topical_fit_score",
    "statistical_evidence",
    "authority_citation",
    "faq_content",
    "query_content_alignment",
)


def build_feature_vector(
    business_text: str | None,
    competitor_texts: list[str | None],
    keywords: list[str],
    queries: list[str],
    zeroshot_classifier=None,
    semantic_model=None,
) -> dict:
    """Assemble the full GEO feature vector for one business's analysis run.

    Returns a dict with two kinds of entries: scalar numeric features (see
    MODEL_FEATURE_NAMES for the fixed-order subset consumed by the trained
    model) and variable-cardinality nested dicts (keyword_hits,
    keyword_relevance, per_query_best_match) kept for UI/explainability but
    NOT part of the model's fixed-order input vector. Use to_model_vector()
    to extract the model-ready numeric array from this dict.

    Falsy business_text is treated as empty (not an error); falsy entries in
    competitor_texts are dropped (a failed competitor scrape must not abort
    the run, per spec section 10).
    """
    business_text = business_text or ""
    competitor_texts = [text for text in competitor_texts if text]

    rule_features = compute_features(business_text, keywords=keywords)

    corpus = [business_text] + competitor_texts
    try:
        vectorizer, matrix = fit_corpus(corpus)
        target_vector = matrix[0]
        competitor_vectors = matrix[1:]
        tfidf_features = {
            "topical_fit_score": topical_fit_score(target_vector, competitor_vectors),
            "keyword_relevance": keyword_relevance_scores(vectorizer, target_vector, keywords),
        }
    except ValueError:
        tfidf_features = {
            "topical_fit_score": 0.0,
            "keyword_relevance": {kw: 0.0 for kw in keywords},
        }

    geo_signal_scores = classify_geo_signals(business_text, classifier=zeroshot_classifier)
    semantic_scores = query_content_alignment(queries, business_text, model=semantic_model)

    return {
        **rule_features,
        **tfidf_features,
        **geo_signal_scores,
        **semantic_scores,
    }


def to_model_vector(features: dict) -> np.ndarray:
    """Extract the fixed-order numeric feature array a trained model consumes.

    Pulls exactly the scalar entries named in MODEL_FEATURE_NAMES, in that
    order, from a dict produced by build_feature_vector. The nested dict
    entries (keyword_hits, keyword_relevance, per_query_best_match) are
    intentionally excluded — they're variable-cardinality and belong to the
    UI/explainability surface, not the model's fixed-order input.
    """
    return np.array([features[name] for name in MODEL_FEATURE_NAMES], dtype=float)
