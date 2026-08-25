import re


def is_business_mentioned(response_text: str, business_name: str) -> bool:
    if not response_text or not business_name:
        return False

    normalized_response = re.sub(r"[^a-z0-9\s]", " ", response_text.lower())
    normalized_name = re.sub(r"[^a-z0-9\s]", " ", business_name.lower()).strip()
    normalized_name = re.sub(r"\s+", " ", normalized_name)
    normalized_response = re.sub(r"\s+", " ", normalized_response)

    if not normalized_name:
        return False

    return normalized_name in normalized_response
