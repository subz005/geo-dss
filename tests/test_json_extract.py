from pipeline.json_extract import extract_json


def test_extract_json_parses_clean_json():
    result = extract_json('{"score": 5, "label": "good"}')

    assert result == {"score": 5, "label": "good"}


def test_extract_json_strips_markdown_fences():
    text = '```json\n{"score": 5}\n```'

    result = extract_json(text)

    assert result == {"score": 5}


def test_extract_json_extracts_object_from_preamble_text():
    text = 'Here is the analysis:\n{"score": 5, "notes": "solid"}\nHope this helps!'

    result = extract_json(text)

    assert result == {"score": 5, "notes": "solid"}


def test_extract_json_extracts_array_from_preamble_text():
    text = 'Recommendations:\n["Add FAQ section", "Cite sources"]\nDone.'

    result = extract_json(text)

    assert result == ["Add FAQ section", "Cite sources"]


def test_extract_json_returns_none_for_unparseable_text():
    result = extract_json("This is not JSON at all, sorry.")

    assert result is None


def test_extract_json_returns_none_for_empty_or_none_text():
    assert extract_json("") is None
    assert extract_json(None) is None


def test_extract_json_prefers_largest_valid_json_blob_when_multiple_present():
    text = (
        'Config example: {"key": "value"}\n'
        'Recommendations:\n'
        '["Add FAQ section", "Cite sources", "Improve readability"]'
    )

    result = extract_json(text)

    assert result == ["Add FAQ section", "Cite sources", "Improve readability"]


def test_extract_json_handles_nested_object_correctly():
    text = 'Result: {"outer": {"inner": 1, "list": [1, 2, 3]}, "flag": true}'

    result = extract_json(text)

    assert result == {"outer": {"inner": 1, "list": [1, 2, 3]}, "flag": True}
