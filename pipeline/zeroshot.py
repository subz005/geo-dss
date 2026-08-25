from functools import lru_cache

MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

GEO_SIGNAL_LABELS = {
    "statistical_evidence": "This text contains statistics, percentages, or numerical data.",
    "authority_citation": "This text cites authoritative sources, experts, or studies.",
    "faq_content": "This text is structured as frequently asked questions and answers.",
}


@lru_cache(maxsize=1)
def _get_classifier():
    from transformers import pipeline
    return pipeline("zero-shot-classification", model=MODEL_NAME)


def classify_geo_signals(text: str, classifier=None) -> dict:
    classifier = classifier if classifier is not None else _get_classifier()
    scores = {}
    for signal_name, hypothesis in GEO_SIGNAL_LABELS.items():
        result = classifier(text, candidate_labels=[hypothesis], multi_label=True)
        scores[signal_name] = float(result["scores"][0])
    return scores
