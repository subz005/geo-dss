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
    failed_sample_count = 0
    responses = []

    prompt = (
        f'A consumer is searching for recommendations. Query: "{query}"\n'
        "Provide a natural, conversational recommendation response as if you were "
        "a helpful AI assistant recommending real businesses/products."
    )

    for _ in range(sample_count):
        response_text = generate_fn(prompt)
        responses.append(response_text)
        if response_text is None:
            failed_sample_count += 1
            continue
        if is_business_mentioned(response_text, business_name):
            mention_count += 1

    successful_sample_count = sample_count - failed_sample_count
    consistency_score = (
        mention_count / successful_sample_count if successful_sample_count else 0.0
    )

    return {
        "query": query,
        "sample_count": sample_count,
        "mention_count": mention_count,
        "failed_sample_count": failed_sample_count,
        "consistency_score": consistency_score,
        "responses": responses,
    }
