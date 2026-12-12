import numpy as np

from pipeline.features import compute_features
from pipeline.scoring import score_components
from pipeline.tfidf import fit_corpus, keyword_relevance_scores, topical_fit_score
from pipeline.zeroshot import classify_geo_signals
from pipeline.semantic import query_content_alignment

# The same five [0, 1] sub-component scores pipeline.scoring's asserted
# weighted formula combines (content_volume, keyword_coverage, ...). Used as
# the ML training pipeline's input vector (see ml/train_model.py) so a
# trained model's learned weights are directly comparable to the asserted
# 20/20/15/15/30 weights — same five inputs, two different ways of combining
# them, which is the whole point of the validation study.
MODEL_FEATURE_NAMES = (
    "content_volume", "keyword_coverage", "keyword_density",
    "content_structure", "competitive_edge",
)


def to_model_vector(features: dict) -> np.ndarray:
    """Converts a raw feature dict (as returned by build_feature_vector) into
    the fixed-order numeric vector the training pipeline expects — the same
    five sub-component scores pipeline.scoring.compute_geo_score weights."""
    components = score_components(features)
    return np.array([components[name] for name in MODEL_FEATURE_NAMES], dtype=float)


def _competitor_ratio(business_value: float, competitor_avg: float) -> float:
    """Squash a business-vs-competitor-average ratio into [0, 1].

    Matching the competitor average maps to 0.5; doubling it (or more) maps
    to 1.0; having no competitor data to compare against maps to 0.5 (neutral
    — neither an advantage nor a penalty).
    """
    if competitor_avg <= 0:
        return 0.5
    return min(business_value / competitor_avg / 2.0, 1.0)


def build_feature_vector(
    business_text: str | None,
    competitor_texts: list[str | None],
    keywords: list[str],
    queries: list[str],
    zeroshot_classifier=None,
    semantic_model=None,
    competitor_names: list[str] | None = None,
) -> dict:
    """Assemble the full GEO feature vector for one business's analysis run.

    Combines rule-based text statistics with three ML techniques run at
    inference time — TF-IDF fit per-business over the competitive corpus,
    zero-shot NLI classification of GEO content signals, and sentence-
    transformer semantic alignment between customer queries and page content
    — per the Investigation Report's scoring pipeline design (section 2.3.3).
    pipeline.scoring consumes this dict directly to compute the weighted
    composite GEO score.

    Falsy business_text is treated as empty (not an error); falsy entries in
    competitor_texts are dropped (a failed competitor scrape must not abort
    the run, per spec section 10). If competitor_names is given (same length
    and order as competitor_texts), the surviving names are paired with their
    text's computed features in the returned "competitor_details" list, for
    the competitor comparison table in the UI.
    """
    business_text = business_text or ""
    if competitor_names is None:
        competitor_names = [None] * len(competitor_texts)
    surviving = [
        (name, text) for name, text in zip(competitor_names, competitor_texts) if text
    ]
    competitor_texts = [text for _, text in surviving]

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

    competitor_rule_features = [
        compute_features(text, keywords=keywords) for text in competitor_texts
    ]
    competitor_details = [
        {
            "name": name,
            "word_count": f["word_count"],
            "keyword_density": f["keyword_density"],
            "keyword_coverage": f["keyword_coverage"],
        }
        for (name, _), f in zip(surviving, competitor_rule_features)
    ]
    if competitor_rule_features:
        competitor_avg_word_count = sum(
            f["word_count"] for f in competitor_rule_features
        ) / len(competitor_rule_features)
        competitor_avg_keyword_density = sum(
            f["keyword_density"] for f in competitor_rule_features
        ) / len(competitor_rule_features)
    else:
        competitor_avg_word_count = 0.0
        competitor_avg_keyword_density = 0.0

    competitive_ratios = {
        "competitor_word_count_ratio": _competitor_ratio(
            rule_features["word_count"], competitor_avg_word_count
        ),
        "competitor_keyword_density_ratio": _competitor_ratio(
            rule_features["keyword_density"], competitor_avg_keyword_density
        ),
    }

    return {
        **rule_features,
        **tfidf_features,
        **geo_signal_scores,
        **semantic_scores,
        **competitive_ratios,
        "competitor_details": competitor_details,
    }
