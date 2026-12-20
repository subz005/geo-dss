from unittest.mock import patch

import pytest

from db.session import make_session_factory
from pipeline.auth import hash_password, log_in, sign_up, verify_password


def _session():
    Session = make_session_factory("sqlite:///:memory:")
    return Session()


def test_hash_password_uses_a_fresh_random_salt_each_time():
    salt1, hash1 = hash_password("correct horse battery staple")
    salt2, hash2 = hash_password("correct horse battery staple")

    assert salt1 != salt2
    assert hash1 != hash2


def test_verify_password_accepts_the_correct_password():
    salt, password_hash = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", salt, password_hash) is True


def test_verify_password_rejects_the_wrong_password():
    salt, password_hash = hash_password("correct horse battery staple")
    assert verify_password("wrong password", salt, password_hash) is False


def test_sign_up_creates_a_user_and_never_stores_the_raw_password():
    session = _session()
    user = sign_up("Owner@Example.com", "supersecret1", "Acme Cams", session)

    assert user.email == "owner@example.com"
    assert user.business_name == "Acme Cams"
    assert user.password_hash != "supersecret1"
    assert "supersecret1" not in user.password_hash


def test_sign_up_rejects_duplicate_email():
    session = _session()
    sign_up("owner@example.com", "supersecret1", "Acme Cams", session)

    with pytest.raises(ValueError, match="already exists"):
        sign_up("owner@example.com", "anotherpassword", "Acme Cams", session)


def test_sign_up_rejects_invalid_email():
    session = _session()
    with pytest.raises(ValueError, match="valid email"):
        sign_up("not-an-email", "supersecret1", "Acme Cams", session)


def test_sign_up_rejects_short_password():
    session = _session()
    with pytest.raises(ValueError, match="at least"):
        sign_up("owner@example.com", "short", "Acme Cams", session)


def test_sign_up_rejects_blank_business_name():
    session = _session()
    with pytest.raises(ValueError, match="business name"):
        sign_up("owner@example.com", "supersecret1", "  ", session)


def test_log_in_succeeds_with_correct_credentials():
    session = _session()
    sign_up("owner@example.com", "supersecret1", "Acme Cams", session)

    user = log_in("owner@example.com", "supersecret1", session)
    assert user is not None
    assert user.email == "owner@example.com"


def test_log_in_is_case_insensitive_on_email():
    session = _session()
    sign_up("owner@example.com", "supersecret1", "Acme Cams", session)

    user = log_in("Owner@Example.com", "supersecret1", session)
    assert user is not None


def test_log_in_fails_with_wrong_password():
    session = _session()
    sign_up("owner@example.com", "supersecret1", "Acme Cams", session)

    assert log_in("owner@example.com", "wrongpassword", session) is None


def test_log_in_fails_for_unknown_email():
    session = _session()
    assert log_in("nobody@example.com", "supersecret1", session) is None


def test_two_sign_ups_with_one_email_at_the_same_moment():
    session = _session()
    sign_up("owner@example.com", "a long password", "Acme", session)
    with patch.object(session, "query") as query:  # the other sign-up is not visible yet
        query.return_value.filter_by.return_value.first.return_value = None
        with pytest.raises(ValueError, match="already exists"):
            sign_up("owner@example.com", "a long password", "Acme", session)
    assert log_in("owner@example.com", "a long password", session) is not None
