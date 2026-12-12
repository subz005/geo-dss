import pytest

from db.models import Business, Competitor, Run
from db.session import make_session_factory
from pipeline.business_repo import (
    business_to_input,
    delete_business,
    get_businesses_for_user,
    parse_custom_competitors,
    save_business,
    update_business,
)


def _session():
    Session = make_session_factory("sqlite:///:memory:")
    return Session()


def test_save_business_creates_a_new_row_scoped_to_the_user():
    session = _session()

    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=["dashcam", "warranty"], queries=["best dashcam"],
        session=session,
    )

    assert business.user_id == 1
    assert business.keywords == "dashcam,warranty"
    assert business.queries == "best dashcam"


def test_save_business_updates_existing_row_instead_of_duplicating():
    session = _session()
    save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="old desc", keywords=["dashcam"], queries=["best dashcam"], session=session,
    )
    save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="new desc", keywords=["dashcam", "warranty"], queries=["best dashcam", "cheap dashcam"],
        session=session,
    )

    all_rows = session.query(Business).filter_by(user_id=1).all()
    assert len(all_rows) == 1
    assert all_rows[0].description == "new desc"
    assert all_rows[0].queries == "best dashcam\ncheap dashcam"


def test_save_business_does_not_collide_across_users_with_same_name_and_url():
    session = _session()
    save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="user 1's business", keywords=[], queries=[], session=session,
    )
    save_business(
        user_id=2, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="user 2's business", keywords=[], queries=[], session=session,
    )

    assert len(get_businesses_for_user(1, session)) == 1
    assert len(get_businesses_for_user(2, session)) == 1
    assert get_businesses_for_user(1, session)[0].description == "user 1's business"
    assert get_businesses_for_user(2, session)[0].description == "user 2's business"


def test_get_businesses_for_user_returns_empty_for_unknown_user():
    session = _session()
    assert get_businesses_for_user(999, session) == []


def test_business_to_input_splits_keywords_and_queries_back_into_lists():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=["dashcam", "warranty"],
        queries=["best dashcam", "cheap dashcam"], session=session,
    )

    result = business_to_input(business)

    assert result["business_id"] == business.id
    assert result["keywords"] == ["dashcam", "warranty"]
    assert result["queries"] == ["best dashcam", "cheap dashcam"]


def test_update_business_modifies_the_same_row_by_id():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="old desc", keywords=["dashcam"], queries=["best dashcam"], session=session,
    )

    updated = update_business(
        business_id=business.id, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="new desc", keywords=["dashcam", "warranty"], queries=["best dashcam"],
        session=session,
    )

    assert updated.id == business.id
    assert updated.description == "new desc"
    assert len(get_businesses_for_user(1, session)) == 1


def test_update_business_renaming_does_not_create_a_duplicate_row():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
    )

    update_business(
        business_id=business.id, name="Acme Dashcams", sector="electronics",
        url="https://acme.test", description="desc", keywords=[], queries=[], session=session,
    )

    all_rows = get_businesses_for_user(1, session)
    assert len(all_rows) == 1
    assert all_rows[0].name == "Acme Dashcams"


def test_update_business_raises_for_unknown_id():
    session = _session()
    with pytest.raises(ValueError, match="No business found"):
        update_business(
            business_id=999, name="Acme Cams", sector="electronics", url="https://acme.test",
            description="", keywords=[], queries=[], session=session,
        )


def test_parse_custom_competitors_parses_name_url_pairs():
    raw = "DirectD, https://directd.com.my\nMachines, https://machines.com.my"

    result = parse_custom_competitors(raw)

    assert result == [
        {"name": "DirectD", "url": "https://directd.com.my"},
        {"name": "Machines", "url": "https://machines.com.my"},
    ]


def test_parse_custom_competitors_adds_https_scheme_when_missing():
    raw = "Senheng, www.senheng.com.my\nCOURTS Malaysia, courts.com.my"

    result = parse_custom_competitors(raw)

    assert result == [
        {"name": "Senheng", "url": "https://www.senheng.com.my"},
        {"name": "COURTS Malaysia", "url": "https://courts.com.my"},
    ]


def test_parse_custom_competitors_leaves_existing_scheme_untouched():
    raw = "DirectD, http://directd.com.my"

    result = parse_custom_competitors(raw)

    assert result == [{"name": "DirectD", "url": "http://directd.com.my"}]


def test_parse_custom_competitors_skips_blank_and_malformed_lines():
    raw = "DirectD, https://directd.com.my\n\nno comma here\n   \n"

    result = parse_custom_competitors(raw)

    assert result == [{"name": "DirectD", "url": "https://directd.com.my"}]


def test_parse_custom_competitors_returns_empty_list_for_blank_input():
    assert parse_custom_competitors("") == []
    assert parse_custom_competitors("   \n  \n") == []


def test_save_business_persists_custom_competitors_raw():
    session = _session()

    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
        custom_competitors_raw="DirectD, https://directd.com.my",
    )

    assert business.custom_competitors == "DirectD, https://directd.com.my"


def test_update_business_persists_custom_competitors_raw():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
    )

    updated = update_business(
        business_id=business.id, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
        custom_competitors_raw="Rival, https://rival.test",
    )

    assert updated.custom_competitors == "Rival, https://rival.test"


def test_business_to_input_exposes_parsed_custom_competitors():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
        custom_competitors_raw="DirectD, https://directd.com.my",
    )

    result = business_to_input(business)

    assert result["custom_competitors_raw"] == "DirectD, https://directd.com.my"
    assert result["custom_competitors"] == [{"name": "DirectD", "url": "https://directd.com.my"}]


def test_business_to_input_returns_empty_custom_competitors_when_not_set():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
    )

    result = business_to_input(business)

    assert result["custom_competitors"] == []


def test_delete_business_removes_it_from_the_users_list():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
    )

    result = delete_business(business.id, user_id=1, session=session)

    assert result is True
    assert get_businesses_for_user(1, session) == []


def test_delete_business_cascades_to_its_competitors_and_runs():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
    )
    business.competitors.append(Competitor(name="Rival Cams", url="https://rival.test"))
    session.add(Run(business_id=business.id, geo_score=42.0, query_count=1, report_json="{}"))
    session.commit()

    delete_business(business.id, user_id=1, session=session)

    assert session.query(Competitor).count() == 0
    assert session.query(Run).count() == 0


def test_delete_business_does_nothing_for_a_different_users_business():
    session = _session()
    business = save_business(
        user_id=1, name="Acme Cams", sector="electronics", url="https://acme.test",
        description="desc", keywords=[], queries=[], session=session,
    )

    result = delete_business(business.id, user_id=2, session=session)

    assert result is False
    assert len(get_businesses_for_user(1, session)) == 1


def test_delete_business_returns_false_for_an_unknown_id_without_raising():
    session = _session()

    result = delete_business(business_id=999, user_id=1, session=session)

    assert result is False
