from unittest.mock import patch, Mock

import requests

from pipeline.scraping import fetch_page, MAX_CONTENT_CHARS
from db.session import make_session_factory


def _mock_response(html: str) -> Mock:
    mock = Mock()
    mock.text = html
    mock.raise_for_status = Mock()
    return mock


def test_fetch_page_strips_nav_and_script_tags():
    html = "<html><body><nav>Menu</nav><script>evil()</script><p>Real content here.</p></body></html>"
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)):
        result = fetch_page("https://example.test/page")

    assert "Menu" not in result
    assert "evil()" not in result
    assert "Real content here." in result


def test_fetch_page_caps_content_length():
    html = "<html><body><p>" + ("word " * 5000) + "</p></body></html>"
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)):
        result = fetch_page("https://example.test/long-page")

    assert len(result) <= MAX_CONTENT_CHARS


def test_fetch_page_returns_none_on_request_failure():
    with patch("pipeline.scraping.requests.get", side_effect=requests.exceptions.ConnectionError("network down")):
        result = fetch_page("https://example.test/unreachable")

    assert result is None


def test_fetch_page_uses_cache_and_skips_second_network_call():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    html = "<html><body><p>Cached content.</p></body></html>"

    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)) as mock_get:
        first = fetch_page("https://example.test/cache-me", session=session)
        second = fetch_page("https://example.test/cache-me", session=session)

    assert first == second
    assert mock_get.call_count == 1


def test_fetch_page_preserves_paragraph_breaks():
    html = "<html><body><p>First paragraph.</p><p>Second paragraph.</p></body></html>"
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)):
        result = fetch_page("https://example.test/paragraphs")

    assert "\n" in result
    lines = [line for line in result.split("\n") if line]
    assert len(lines) >= 2


def test_fetch_page_returns_content_even_if_cache_write_fails():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    html = "<html><body><p>Some content.</p></body></html>"

    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)):
        with patch.object(session, "commit", side_effect=Exception("db write failed")):
            result = fetch_page("https://example.test/write-fails", session=session)

    assert result is not None
    assert "Some content." in result


def test_fetch_page_returns_none_if_html_cleaning_raises():
    html = "<html><body><p>content</p></body></html>"
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)):
        with patch("pipeline.scraping._clean_html_to_text", side_effect=Exception("parse error")):
            result = fetch_page("https://example.test/parse-fails")

    assert result is None
