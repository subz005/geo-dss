from db.models import Business, Run
from db.session import make_session_factory
from pipeline.history import get_run_history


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
