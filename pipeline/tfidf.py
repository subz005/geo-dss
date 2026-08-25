import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def fit_corpus(documents: list[str]) -> tuple[TfidfVectorizer, np.ndarray]:
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    return vectorizer, matrix.toarray()


def topical_fit_score(target_vector: np.ndarray, competitor_vectors: np.ndarray) -> float:
    if competitor_vectors.shape[0] == 0:
        return 0.0
    centroid = competitor_vectors.mean(axis=0, keepdims=True)
    similarity = cosine_similarity(target_vector.reshape(1, -1), centroid)[0][0]
    return float(similarity)


def keyword_relevance_scores(
    vectorizer: TfidfVectorizer, target_vector: np.ndarray, keywords: list[str]
) -> dict:
    vocabulary = vectorizer.vocabulary_
    max_weight = target_vector.max() if target_vector.max() > 0 else 1.0
    scores = {}
    for keyword in keywords:
        index = vocabulary.get(keyword.lower())
        raw_weight = target_vector[index] if index is not None else 0.0
        scores[keyword] = float(raw_weight / max_weight)
    return scores
