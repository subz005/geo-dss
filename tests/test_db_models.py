from db.models import Business, Competitor, Run, GeminiResponseCache
from db.session import make_session_factory


def test_business_cascade_delete_removes_competitors():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    business = Business(name="Acme Cams", sector="electronics", url="https://acme.example")
    business.competitors.append(Competitor(name="Rival Cams", url="https://rival.example"))
    session.add(business)
    session.commit()

    assert session.query(Competitor).count() == 1

    session.delete(business)
    session.commit()

    assert session.query(Competitor).count() == 0


def test_business_custom_competitors_defaults_to_empty_string():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    business = Business(name="Acme Cams", sector="electronics", url="https://acme.example")
    session.add(business)
    session.commit()

    stored = session.query(Business).filter_by(name="Acme Cams").one()
    assert stored.custom_competitors == ""


def test_run_stores_report_json():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    business = Business(name="Acme Cams", sector="electronics", url="https://acme.example")
    session.add(business)
    session.commit()

    run = Run(business_id=business.id, geo_score=72.5, query_count=3, report_json='{"score": 72.5}')
    session.add(run)
    session.commit()

    stored = session.query(Run).filter_by(business_id=business.id).one()
    assert stored.geo_score == 72.5
    assert stored.report_json == '{"score": 72.5}'


def test_gemini_response_cache_enforces_unique_cache_key():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()

    session.add(GeminiResponseCache(cache_key="abc123", response_text="first"))
    session.commit()

    from sqlalchemy.exc import IntegrityError

    session.add(GeminiResponseCache(cache_key="abc123", response_text="second"))
    try:
        session.commit()
        assert False, "expected IntegrityError on duplicate cache_key"
    except IntegrityError:
        session.rollback()
