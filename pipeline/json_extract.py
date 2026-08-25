import json
import re


def _find_all_start_indices(text: str, char: str) -> list[int]:
    return [i for i, c in enumerate(text) if c == char]


def _try_decode_at(text: str, start: int):
    decoder = json.JSONDecoder()
    try:
        value, end = decoder.raw_decode(text, start)
        return value, end - start
    except json.JSONDecodeError:
        return None


def extract_json(text: str | None) -> dict | list | None:
    if not text:
        return None

    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    candidates = []
    for char in ("{", "["):
        for start in _find_all_start_indices(cleaned, char):
            result = _try_decode_at(cleaned, start)
            if result is not None:
                candidates.append(result)

    if not candidates:
        return None

    best_value, _ = max(candidates, key=lambda item: item[1])
    return best_value
