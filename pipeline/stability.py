from pipeline.gemini_client import generate_text
from pipeline.mention_detection import is_business_mentioned

DEFAULT_STABILITY_SAMPLES = 3


def run_stability_check(
    query: str,
    business_name: str,
    sample_count: int = DEFAULT_STABILITY_SAMPLES,
    generate_fn=generate_text,
) -> dict:
    mention_count = 0
    responses = []

    for _ in range(sample_count):
        prompt = (
            f'A consumer is searching for recommendations. Query: "{query}"\n'
            "Provide a natural, conversational recommendation response as if you were "
            "a helpful AI assistant recommending real businesses/products."
        )
        response_text = generate_fn(prompt)
        responses.append(response_text)
        if is_business_mentioned(response_text or "", business_name):
            mention_count += 1

    consistency_score = mention_count / sample_count if sample_count else 0.0

    return {
        "query": query,
        "sample_count": sample_count,
        "mention_count": mention_count,
        "consistency_score": consistency_score,
        "responses": responses,
    }
