from db.models import Business, Competitor, Run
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
