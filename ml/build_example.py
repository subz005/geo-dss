from pipeline.scraping import fetch_page
from pipeline.assemble import build_feature_vector, to_model_vector
from pipeline.mention_detection import is_business_mentioned
from pipeline.gemini_cache import cached_generate_text
from pipeline.gemini_client import generate_text


def build_labeled_example(
    business: dict,
    competitors: list[dict],
    query: str,
    session=None,
    fetch_fn=fetch_page,
    generate_fn=generate_text,
    zeroshot_classifier=None,
    semantic_model=None,
) -> dict | None:
    business_text = fetch_fn(business["url"], session=session)
    if business_text is None:
        return None

    competitor_texts = [fetch_fn(comp["url"], session=session) for comp in competitors]

    keywords = business.get("keywords", [])

    features = build_feature_vector(
        business_text=business_text,
        competitor_texts=competitor_texts,
        keywords=keywords,
        queries=[query],
        zeroshot_classifier=zeroshot_classifier,
        semantic_model=semantic_model,
    )

    prompt = (
        f'A consumer is searching for recommendations. Query: "{query}"\n'
        "Provide a natural, conversational recommendation response as if you were "
        "a helpful AI assistant recommending real businesses/products."
    )
    response_text = cached_generate_text(prompt, session=session, generate_fn=generate_fn)

    if response_text is None:
        return None

    label = 1 if is_business_mentioned(response_text, business["name"]) else 0

    return {
        "business_name": business["name"],
        "sector": business.get("sector", ""),
        "query": query,
        "label": label,
        "feature_vector": to_model_vector(features).tolist(),
    }
