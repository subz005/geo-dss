from pipeline.features import compute_features
from pipeline.tfidf import fit_corpus, keyword_relevance_scores, topical_fit_score
from pipeline.zeroshot import classify_geo_signals
from pipeline.semantic import query_content_alignment


def build_feature_vector(
    business_text: str,
    competitor_texts: list[str],
    keywords: list[str],
    queries: list[str],
    zeroshot_classifier=None,
    semantic_model=None,
) -> dict:
    rule_features = compute_features(business_text, keywords=keywords)

    corpus = [business_text] + competitor_texts
    vectorizer, matrix = fit_corpus(corpus)
    target_vector = matrix[0]
    competitor_vectors = matrix[1:]

    tfidf_features = {
        "topical_fit_score": topical_fit_score(target_vector, competitor_vectors),
        "keyword_relevance": keyword_relevance_scores(vectorizer, target_vector, keywords),
    }

    geo_signal_scores = classify_geo_signals(business_text, classifier=zeroshot_classifier)
    semantic_scores = query_content_alignment(queries, business_text, model=semantic_model)

    return {
        **rule_features,
        **tfidf_features,
        **geo_signal_scores,
        **semantic_scores,
    }
