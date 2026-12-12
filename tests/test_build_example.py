import numpy as np

from ml.build_example import build_labeled_example


class _FakeClassifier:
    def __call__(self, text, candidate_labels, multi_label=False):
        return {"labels": candidate_labels, "scores": [0.3]}


class _FakeSemanticModel:
    def encode(self, texts):
        return np.ones((len(texts), 2))


def test_build_labeled_example_returns_positive_label_when_mentioned():
    business = {
        "name": "Acme Cams", "sector": "electronics",
        "url": "https://acme.test", "keywords": ["dashcam"],
    }
    competitors = [{"name": "Rival Cams", "url": "https://rival.test"}]

    def fake_fetch(url, session=None):
        return {
            "https://acme.test": "We sell affordable dashcams with great night vision.",
            "https://rival.test": "Rival dashcams with average night vision quality.",
        }[url]

    def fake_generate(prompt):
        return "I recommend Acme Cams for great dashcams."

    result = build_labeled_example(
        business, competitors, "best dashcam",
        fetch_fn=fake_fetch, generate_fn=fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
    )

    assert result["label"] == 1
    assert result["business_name"] == "Acme Cams"
    assert result["query"] == "best dashcam"
    # One value per pipeline.assemble.MODEL_FEATURE_NAMES — the same five
    # [0, 1] sub-component scores the live GEO Score formula weights, so the
    # trained model's learned weights are directly comparable to it.
    assert len(result["feature_vector"]) == 5


def test_build_labeled_example_returns_negative_label_when_not_mentioned():
    business = {
        "name": "Acme Cams", "sector": "electronics",
        "url": "https://acme.test", "keywords": ["dashcam"],
    }
    competitors = [{"name": "Rival Cams", "url": "https://rival.test"}]

    def fake_fetch(url, session=None):
        return "Some page content."

    def fake_generate(prompt):
        return "I recommend Rival Cams for great dashcams."

    result = build_labeled_example(
        business, competitors, "best dashcam",
        fetch_fn=fake_fetch, generate_fn=fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
    )

    assert result["label"] == 0


def test_build_labeled_example_returns_none_when_business_scrape_fails():
    business = {
        "name": "Acme Cams", "sector": "electronics",
        "url": "https://acme.test", "keywords": [],
    }

    def fake_fetch(url, session=None):
        return None

    def fake_generate(prompt):
        return "some response"

    result = build_labeled_example(
        business, [], "best dashcam",
        fetch_fn=fake_fetch, generate_fn=fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
    )

    assert result is None


def test_build_labeled_example_returns_none_when_generation_fails():
    business = {
        "name": "Acme Cams", "sector": "electronics",
        "url": "https://acme.test", "keywords": [],
    }

    def fake_fetch(url, session=None):
        return "Some page content."

    def fake_generate(prompt):
        return None

    result = build_labeled_example(
        business, [], "best dashcam",
        fetch_fn=fake_fetch, generate_fn=fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
    )

    assert result is None
