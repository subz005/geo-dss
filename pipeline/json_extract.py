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
    """Extract a JSON object or array from LLM response text.

    Tries a direct parse first (after stripping markdown code fences). If that
    fails, scans every '{' and '[' position in the text using a real JSON
    parser (json.JSONDecoder.raw_decode) — not naive string index matching —
    and returns the LARGEST successfully-parsed structure found. This handles
    responses with preamble/postamble prose and correctly ignores small
    example/formatting snippets the model may include before its real answer,
    on the heuristic that the real payload tends to be the more substantial
    structure. Returns None if nothing parses.
    """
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
