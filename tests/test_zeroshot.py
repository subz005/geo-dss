from pipeline.zeroshot import classify_geo_signals, GEO_SIGNAL_LABELS


class _FakeClassifier:
    def __init__(self, score: float):
        self.score = score

    def __call__(self, text, candidate_labels, multi_label=False):
        return {"labels": candidate_labels, "scores": [self.score]}


def test_classify_geo_signals_returns_all_three_signal_keys():
    fake = _FakeClassifier(score=0.8)
    result = classify_geo_signals("Some page text.", classifier=fake)

    assert set(result.keys()) == set(GEO_SIGNAL_LABELS.keys())
    assert all(0.0 <= v <= 1.0 for v in result.values())


def test_classify_geo_signals_uses_classifier_scores_directly():
    fake = _FakeClassifier(score=0.35)
    result = classify_geo_signals("Some page text.", classifier=fake)

    assert result["statistical_evidence"] == 0.35
    assert result["authority_citation"] == 0.35
    assert result["faq_content"] == 0.35


class _KwargRecordingClassifier:
    def __init__(self, score: float):
        self.score = score
        self.received_multi_label = None

    def __call__(self, text, candidate_labels, multi_label=False):
        self.received_multi_label = multi_label
        return {"labels": candidate_labels, "scores": [self.score]}


def test_classify_geo_signals_passes_multi_label_true():
    fake = _KwargRecordingClassifier(score=0.5)
    classify_geo_signals("Some page text.", classifier=fake)

    assert fake.received_multi_label is True
