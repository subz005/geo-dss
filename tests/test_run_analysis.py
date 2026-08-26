# tests/test_run_analysis.py
import numpy as np

from db.models import Business, Run
from db.session import make_session_factory
from pipeline.run_analysis import run_full_analysis


class _FakeClassifier:
    def __call__(self, text, candidate_labels, multi_label=False):
        return {"labels": candidate_labels, "scores": [0.3]}


class _FakeSemanticModel:
    def encode(self, texts):
        return np.ones((len(texts), 2))


class _FakeLogisticRegression:
    coef_ = np.zeros((1, 13))
    intercept_ = np.array([0.0])

    def predict_proba(self, X):
        return np.array([[0.4, 0.6]])


class _FakeScaler:
    def transform(self, X):
        return X


class _FakePipeline:
    def __init__(self):
        self._steps = [_FakeScaler(), _FakeLogisticRegression()]

    def __getitem__(self, index):
        return self._steps[index]

    def predict_proba(self, X):
        return self._steps[-1].predict_proba(X)


def _fake_fetch(url, session=None):
    return "We sell great products with excellent customer service and detailed FAQs."


def _fake_generate(prompt):
    if "JSON object" in prompt:
        return (
            '{"visibility_explanation": "Decent visibility.", '
            '"recommendations": [{"action": "Add more content", "target_feature": "word_count"}], '
            '"content_suggestions": {"rewritten_description": "Better copy.", '
            '"blog_post_ideas": ["Idea 1"], "faq_pairs": [{"question": "Q?", "answer": "A."}]}}'
        )
    return "I recommend Acme Cams for great products."


def test_run_full_analysis_produces_report_and_persists_to_db():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    artifact = {"model": _FakePipeline(), "feature_names": ["f"] * 13}
    pools = {"electronics": [{"name": "Rival Cams", "url": "https://rival.test", "keywords": []}]}

    report = run_full_analysis(
        business_name="Acme Cams",
        sector="electronics",
        url="https://acme.test",
        description="We sell dashcams.",
        keywords=["dashcam"],
        queries=["best dashcam"],
        session=session,
        pools=pools,
        fetch_fn=_fake_fetch,
        generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
        artifact=artifact,
    )

    assert 0.0 <= report["geo_score"] <= 100.0
    assert report["visibility_explanation"] == "Decent visibility."
    assert len(report["recommendations"]) == 1
    assert "estimated_uplift" in report["recommendations"][0]
    assert report["run_id"] is not None
    assert "features" in report

    stored_business = session.query(Business).filter_by(name="Acme Cams").one()
    stored_run = session.query(Run).filter_by(business_id=stored_business.id).one()
    assert stored_run.geo_score == report["geo_score"]


def test_run_full_analysis_handles_total_generation_failure_gracefully():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    artifact = {"model": _FakePipeline(), "feature_names": ["f"] * 13}
    pools = {"electronics": []}

    def failing_generate(prompt):
        return None

    report = run_full_analysis(
        business_name="Acme Cams",
        sector="electronics",
        url="https://acme.test",
        description="We sell dashcams.",
        keywords=["dashcam"],
        queries=["best dashcam"],
        session=session,
        pools=pools,
        fetch_fn=_fake_fetch,
        generate_fn=failing_generate,
        zeroshot_classifier=_FakeClassifier(),
        semantic_model=_FakeSemanticModel(),
        artifact=artifact,
    )

    assert 0.0 <= report["geo_score"] <= 100.0
    assert report["visibility_explanation"] is None
    assert report["recommendations"] == []


def test_run_full_analysis_reuses_existing_business_across_runs():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    artifact = {"model": _FakePipeline(), "feature_names": ["f"] * 13}
    pools = {"electronics": []}

    report1 = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
        artifact=artifact,
    )
    report2 = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
        artifact=artifact,
    )

    assert report1["business_id"] == report2["business_id"]
    assert report1["run_id"] != report2["run_id"]

    from pipeline.history import get_run_history

    history = get_run_history(report2["business_id"], session)
    assert len(history) == 2
