# tests/test_run_analysis.py
import numpy as np
import pytest

from db.models import Business, Run
from db.session import make_session_factory
from pipeline.run_analysis import SiteUnreachableError, run_full_analysis


class _FakeClassifier:
    def __call__(self, text, candidate_labels, multi_label=False):
        return {"labels": candidate_labels, "scores": [0.3]}


class _FakeSemanticModel:
    def encode(self, texts):
        return np.ones((len(texts), 2))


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
    )

    assert 0.0 <= report["geo_score"] <= 100.0
    assert report["category"] in {"Excellent", "Good", "Average", "Below Average", "Poor"}
    assert 0.0 <= report["ai_visibility_estimate"] <= 10.0
    assert report["visibility_explanation"] == "Decent visibility."
    assert len(report["recommendations"]) == 1
    assert "estimated_uplift" in report["recommendations"][0]
    assert report["run_id"] is not None
    assert "features" in report
    assert report["score_meaning"]
    assert len(report["competitor_analysis"]) == 2  # target business + Rival Cams
    assert report["competitor_analysis"][0]["name"] == "Acme Cams"
    assert report["competitor_analysis"][0]["is_target"] is True

    stored_business = session.query(Business).filter_by(name="Acme Cams").one()
    stored_run = session.query(Run).filter_by(business_id=stored_business.id).one()
    assert stored_run.geo_score == report["geo_score"]


def test_run_full_analysis_handles_total_generation_failure_gracefully():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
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
    )

    assert 0.0 <= report["geo_score"] <= 100.0
    assert report["visibility_explanation"] is None
    assert report["recommendations"] == []


def test_run_full_analysis_reuses_existing_business_across_runs():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    pools = {"electronics": []}

    report1 = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
    )
    report2 = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
    )

    assert report1["business_id"] == report2["business_id"]
    assert report1["run_id"] != report2["run_id"]

    from pipeline.history import get_run_history

    history = get_run_history(report2["business_id"], session)
    assert len(history) == 2


def test_run_full_analysis_scopes_businesses_by_user_and_does_not_collide():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    pools = {"electronics": []}

    report_user_1 = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
        user_id=1,
    )
    report_user_2 = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
        user_id=2,
    )

    assert report_user_1["business_id"] != report_user_2["business_id"]


def test_run_full_analysis_uses_business_id_directly_when_given():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    pools = {"electronics": []}

    from pipeline.business_repo import save_business

    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=["dashcam"], queries=["best dashcam"], session=session,
    )

    report = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=["dashcam"], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
        business_id=business.id, user_id=1,
    )

    assert report["business_id"] == business.id


def test_run_full_analysis_uses_custom_competitors_instead_of_the_sector_pool():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    # A pool competitor that should NOT appear once custom_competitors is given.
    pools = {"electronics": [{"name": "Pool Rival", "url": "https://poolrival.test", "keywords": []}]}
    custom = [{"name": "My Chosen Rival", "url": "https://chosenrival.test"}]

    report = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=["dashcam"], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
        custom_competitors=custom,
    )

    competitor_names = [c["name"] for c in report["competitor_analysis"]]
    assert "My Chosen Rival" in competitor_names
    assert "Pool Rival" not in competitor_names


def test_run_full_analysis_falls_back_to_sector_pool_when_no_custom_competitors_given():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    pools = {"electronics": [{"name": "Pool Rival", "url": "https://poolrival.test", "keywords": []}]}

    report = run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=["dashcam"], queries=["best dashcam"],
        session=session, pools=pools, fetch_fn=_fake_fetch, generate_fn=_fake_generate,
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(),
        custom_competitors=None,
    )

    competitor_names = [c["name"] for c in report["competitor_analysis"]]
    assert "Pool Rival" in competitor_names


def _run(session, **options):
    return run_full_analysis(
        business_name="Acme Cams", sector="electronics", url="https://acme.test", description="",
        keywords=[], queries=["best dashcam"], session=session, pools={"electronics": []},
        zeroshot_classifier=_FakeClassifier(), semantic_model=_FakeSemanticModel(), **options,
    )


def test_an_unreachable_site_is_reported_instead_of_scored():
    session = make_session_factory("sqlite:///:memory:")()
    with pytest.raises(SiteUnreachableError, match="https://acme.test"):
        _run(session, fetch_fn=lambda url, session=None: None, generate_fn=_fake_generate)
    assert session.query(Run).count() == 0


def test_without_any_api_key_the_score_still_works(monkeypatch):
    for platform in ("GEMINI", "OPENAI", "ANTHROPIC", "PERPLEXITY", "GROQ"):
        monkeypatch.setenv(f"{platform}_API_KEY", "")
    report = _run(make_session_factory("sqlite:///:memory:")(), fetch_fn=_fake_fetch)
    assert report["geo_score"] > 0
    stability = report["stability_results"][0]
    assert stability["failed_sample_count"] == stability["sample_count"]
