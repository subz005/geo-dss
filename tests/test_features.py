from pipeline.features import compute_features


def test_word_count_and_sentence_length():
    text = "Cameras are great. They record clearly. Buy one today."
    result = compute_features(text)

    assert result["word_count"] == 9
    assert result["paragraph_count"] == 1
    assert round(result["avg_sentence_length"], 2) == 3.0


def test_keyword_density_and_coverage():
    text = "Our dashcam has great dashcam footage. The dashcam is affordable."
    result = compute_features(text, keywords=["dashcam", "warranty"])

    assert result["keyword_hits"]["dashcam"] == 3
    assert result["keyword_hits"]["warranty"] == 0
    assert result["unique_keywords_hit"] == 1
    assert result["keyword_coverage"] == 0.5
    assert result["total_keyword_hits"] == 3


def test_empty_text_does_not_crash():
    result = compute_features("", keywords=["dashcam"])

    assert result["word_count"] == 0
    assert result["avg_sentence_length"] == 0.0
    assert result["keyword_density"] == 0.0
    assert result["flesch_kincaid_grade"] == 0.0
