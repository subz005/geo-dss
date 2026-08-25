from pipeline.mention_detection import is_business_mentioned


def test_detects_exact_mention():
    response = "I recommend checking out Acme Cams for great dashcams."

    assert is_business_mentioned(response, "Acme Cams") is True


def test_detects_mention_case_insensitively():
    response = "acme cams offers great value."

    assert is_business_mentioned(response, "Acme Cams") is True


def test_detects_mention_despite_punctuation_differences():
    response = "Check out Acme Cams! They're great."

    assert is_business_mentioned(response, "Acme Cams,") is True


def test_no_mention_returns_false():
    response = "I recommend checking out Rival Cams for great dashcams."

    assert is_business_mentioned(response, "Acme Cams") is False


def test_empty_inputs_return_false():
    assert is_business_mentioned("", "Acme Cams") is False
    assert is_business_mentioned("Some text", "") is False
