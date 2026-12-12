import json

from db.models import Business, Run
from db.session import make_session_factory
from pipeline.history import get_run_history, get_run_report


def test_get_run_history_returns_runs_newest_first():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    business = Business(name="Acme Cams", sector="electronics", url="https://acme.test")
    session.add(business)
    session.commit()

    run1 = Run(business_id=business.id, geo_score=50.0, query_count=1, report_json="{}")
    session.add(run1)
    session.commit()

    run2 = Run(business_id=business.id, geo_score=65.0, query_count=1, report_json="{}")
    session.add(run2)
    session.commit()

    history = get_run_history(business.id, session)

    assert len(history) == 2
    assert history[0]["geo_score"] == 65.0
    assert history[1]["geo_score"] == 50.0


def test_get_run_history_returns_empty_list_for_unknown_business():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    history = get_run_history(999, session)

    assert history == []


def test_get_run_report_returns_stored_report_with_ids_filled_in():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    business = Business(name="Acme Cams", sector="electronics", url="https://acme.test")
    session.add(business)
    session.commit()

    run = Run(
        business_id=business.id, geo_score=72.0, query_count=1,
        report_json=json.dumps({"geo_score": 72.0, "business_name": "Acme Cams"}),
    )
    session.add(run)
    session.commit()

    report = get_run_report(run.id, session)

    assert report["geo_score"] == 72.0
    assert report["business_name"] == "Acme Cams"
    assert report["run_id"] == run.id
    assert report["business_id"] == business.id


def test_get_run_report_returns_none_for_unknown_run():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    assert get_run_report(999, session) is None
