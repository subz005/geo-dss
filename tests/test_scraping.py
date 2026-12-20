from datetime import timedelta
from io import BytesIO
from unittest.mock import patch

import pytest
import requests

from db.models import ScrapedPageCache
from pipeline.scraping import fetch_page, CACHE_LIFETIME, MAX_CONTENT_CHARS
from db.session import make_session_factory


@pytest.fixture(autouse=True)
def _public_internet(monkeypatch):
    """Every host is public, except names that contain "internal"."""
    def lookup(host, port):
        return [(2, 1, 6, "", ("192.168.1.1" if "internal" in host else "93.184.216.34", 0))]

    monkeypatch.setattr("pipeline.scraping.socket.getaddrinfo", lookup)


def _mock_response(html: str | bytes, location: str | None = None, content_type: str = "text/html") -> requests.Response:
    response = requests.Response()
    response.status_code = 302 if location else 200
    response.headers["content-type"] = content_type
    if location:
        response.headers["location"] = location
    response.raw = BytesIO(html if isinstance(html, bytes) else html.encode())
    return response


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


def test_fetch_page_adds_https_scheme_when_url_has_none():
    html = "<html><body><p>Real content here.</p></body></html>"
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)) as mock_get:
        fetch_page("www.senheng.com.my")

    called_url = mock_get.call_args[0][0]
    assert called_url == "https://www.senheng.com.my"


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


def test_fetch_page_returns_none_for_a_bot_protection_challenge_page():
    # A real-world Incapsula/Akamai/Cloudflare challenge page: HTTP 200, but
    # no extractable text after stripping script/style tags.
    html = '<html><head><meta name="robots" content="noindex,nofollow"></head><body><script src="/_Incapsula_Resource?x=1"></script></body></html>'
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)):
        result = fetch_page("https://example.test/blocked")

    assert result is None


def test_fetch_page_does_not_cache_an_empty_scrape():
    Session = make_session_factory("sqlite:///:memory:")
    session = Session()
    empty_html = "<html><body><script>only script content</script></body></html>"
    real_html = "<html><body><p>Real content, now that the block lifted.</p></body></html>"

    with patch("pipeline.scraping.requests.get", return_value=_mock_response(empty_html)):
        first = fetch_page("https://example.test/retry-me", session=session)
    assert first is None

    with patch("pipeline.scraping.requests.get", return_value=_mock_response(real_html)):
        second = fetch_page("https://example.test/retry-me", session=session)
    assert second is not None
    assert "Real content" in second


def test_fetch_page_reads_a_page_again_once_its_cache_entry_expires():
    session = make_session_factory("sqlite:///:memory:")()
    url = "https://example.test/improved"

    def fetch(html):
        with patch("pipeline.scraping.requests.get", return_value=_mock_response(html)):
            return fetch_page(url, session=session)

    assert fetch("<p>Before.</p>") == "Before."
    assert fetch("<p>After.</p>") == "Before."
    entry = session.query(ScrapedPageCache).one()
    entry.fetched_at -= CACHE_LIFETIME + timedelta(minutes=1)
    session.commit()
    assert fetch("<p>After.</p>") == "After."
    assert fetch("<p>Later.</p>") == "After."


def test_fetch_page_never_reads_private_addresses():
    with patch("pipeline.scraping.requests.get") as get:
        assert fetch_page("http://internal.test/admin") is None
    get.assert_not_called()


def test_fetch_page_follows_redirects_but_not_to_private_addresses():
    page = _mock_response("<p>Moved here.</p>")
    with patch("pipeline.scraping.requests.get", side_effect=[_mock_response("", "/new"), page]) as get:
        assert fetch_page("https://example.test/old") == "Moved here."
    assert get.call_args[0][0] == "https://example.test/new"

    with patch(
        "pipeline.scraping.requests.get", side_effect=[_mock_response("", "http://internal.test/"), page]
    ) as get:
        assert fetch_page("https://example.test/old") is None
    assert get.call_count == 1


def test_fetch_page_gives_up_on_endless_redirects():
    with patch("pipeline.scraping.requests.get", return_value=_mock_response("", "/again")):
        assert fetch_page("https://example.test/loop") is None


@pytest.mark.parametrize("page, content_type", [
    ('<meta charset="utf-8"><p>Café 咖啡</p>'.encode(), "text/html"),
    ("<p>Café 咖啡</p>".encode(), "text/html; charset=utf-8"),
    ("<p>Café 咖啡</p>".encode("gb18030"), "text/html; charset=gb18030"),
])
def test_fetch_page_reads_accents_and_other_scripts(page, content_type):
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(page, content_type=content_type)):
        assert fetch_page("https://example.test/cafe") == "Café 咖啡"


def test_fetch_page_refuses_files_that_are_not_pages():
    with patch(
        "pipeline.scraping.requests.get",
        return_value=_mock_response(b"%PDF-1.4 stream", content_type="application/pdf"),
    ):
        assert fetch_page("https://example.test/menu.pdf") is None


def test_fetch_page_stops_downloading_a_huge_page(monkeypatch):
    monkeypatch.setattr("pipeline.scraping.MAX_DOWNLOAD_BYTES", 10)
    page = b"<p>" + b"a" * 65536 + b"END</p>"
    with patch("pipeline.scraping.requests.get", return_value=_mock_response(page)):
        with patch("pipeline.scraping._clean_html_to_text", side_effect=lambda body, charset: str(len(body))):
            assert fetch_page("https://example.test/huge") == "65536"


def test_fetch_page_ignores_spaces_around_the_address():
    with patch("pipeline.scraping.requests.get", return_value=_mock_response("<p>Hi</p>")) as get:
        fetch_page(" https://example.test ")
    assert get.call_args[0][0] == "https://example.test"
