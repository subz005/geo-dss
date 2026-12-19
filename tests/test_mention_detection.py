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


def test_a_name_inside_a_longer_word_is_not_a_mention():
    assert is_business_mentioned("Try some pineapple juice.", "Apple") is False
    assert is_business_mentioned("Try Apple's store.", "Apple") is True


def test_names_in_other_scripts_and_with_accents():
    assert is_business_mentioned("我推荐小米手机。", "小米") is True
    assert is_business_mentioned("Visit Cafe Deja!", "Café Déjà") is True
