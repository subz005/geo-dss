import re
from functools import lru_cache

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip()]


def query_content_alignment(queries: list[str], page_text: str, model=None) -> dict:
    model = model if model is not None else _get_model()
    sentences = _split_sentences(page_text)
    if not sentences or not queries:
        return {"query_content_alignment": 0.0, "per_query_best_match": {}}

    sentence_embeddings = model.encode(sentences)
    query_embeddings = model.encode(queries)

    per_query_best_match = {}
    max_similarities = []
    for query, query_embedding in zip(queries, query_embeddings):
        similarities = cosine_similarity(query_embedding.reshape(1, -1), sentence_embeddings)[0]
        best_index = int(np.argmax(similarities))
        per_query_best_match[query] = {
            "sentence": sentences[best_index],
            "similarity": float(similarities[best_index]),
        }
        max_similarities.append(similarities[best_index])

    alignment_score = float(np.mean(max_similarities))
    return {"query_content_alignment": alignment_score, "per_query_best_match": per_query_best_match}
