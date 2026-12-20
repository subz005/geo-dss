import ipaddress
import re
import socket
from datetime import datetime, timedelta, timezone
from email.message import Message
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
from sqlalchemy.orm import Session

from db.models import ScrapedPageCache

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
ACCEPT_LANGUAGE = "en-US,en;q=0.9"
REQUEST_TIMEOUT_SECONDS = 12
MAX_CONTENT_CHARS = 12000
MAX_DOWNLOAD_BYTES = 5_000_000
MAX_REDIRECTS = 5
PAGE_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
# Long enough that repeating a run is quick, short enough that a site the user
# has just improved is read again the next day.
CACHE_LIFETIME = timedelta(days=1)
STRIP_TAGS = ["script", "style", "header", "footer", "nav", "aside"]


def _clean_html_to_text(html: bytes, charset: str | None = None) -> str:
    # Given bytes, BeautifulSoup also finds a charset that is only declared inside the page.
    soup = BeautifulSoup(html, "html.parser", from_encoding=charset)
    for tag_name in STRIP_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    text = "\n".join(lines)
    return text[:MAX_CONTENT_CHARS]


def _is_private(url: str) -> bool:
    """True for addresses inside this computer or its network. Users type the
    URLs, so without this check a hosted copy of the app could be used to read
    pages that only its server can reach."""
    try:
        found = socket.getaddrinfo(urlsplit(url).hostname, None)
    except (OSError, UnicodeError):
        return False  # no such host: the request itself will fail
    return any(not ipaddress.ip_address(entry[4][0].split("%")[0]).is_global for entry in found)


def _get(url: str) -> tuple[bytes, str | None]:
    """The page's bytes and the charset its server declared, if any."""
    for _ in range(MAX_REDIRECTS + 1):
        if _is_private(url):
            raise requests.RequestException(f"{url} is a private address")
        with requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Language": ACCEPT_LANGUAGE},
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
            stream=True,
        ) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["location"])
                continue
            response.raise_for_status()
            content_type = Message()
            content_type["content-type"] = response.headers.get("content-type", "text/html")
            if content_type.get_content_type() not in PAGE_TYPES:
                raise requests.RequestException(f"{url} is not a web page")
            body = b""
            for chunk in response.iter_content(65536):
                body += chunk
                if len(body) >= MAX_DOWNLOAD_BYTES:
                    break
            return body, content_type.get_content_charset()
    raise requests.TooManyRedirects(url)


def fetch_page(url: str, session: Session | None = None) -> str | None:
    # A URL typed without a scheme (e.g. "www.example.com" instead of
    # "https://www.example.com") makes requests.get() raise MissingSchema,
    # which the except clause below silently turns into None — indistinguishable
    # from a genuinely unreachable site. Normalizing here means a scheme-less
    # URL already saved from an earlier, unvalidated input (see
    # pipeline.business_repo.parse_custom_competitors) self-heals on its next
    # fetch rather than failing forever.
    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    cached = None
    if session is not None:
        cached = session.query(ScrapedPageCache).filter_by(url=url).first()
        if cached is not None and now - cached.fetched_at < CACHE_LIFETIME:
            return cached.content

    try:
        content = _clean_html_to_text(*_get(url))
    except requests.RequestException:
        return None
    except Exception:
        # BeautifulSoup parsing on arbitrary real-world HTML is the one other
        # failure mode here; the global constraint requires this to degrade
        # to None rather than propagate, same as a network failure.
        return None

    # A 200 response with no extractable text is indistinguishable, at this
    # layer, from a page that's just genuinely thin -- but in practice it is
    # almost always a bot-protection challenge page (Incapsula, Akamai,
    # Cloudflare's "Enable JavaScript" interstitial) or a JS-only storefront
    # that never renders real content server-side. Treating it as a real
    # result and caching it would lock in that empty scrape until the cache
    # entry expires, so a transient block would not be retried. Degrading to
    # None here, the same as a network failure, means the caller (and
    # pipeline.assemble.build_feature_vector's `if text` filter) treats a
    # blocked competitor exactly like an unreachable one, and a later run
    # gets a fresh attempt instead of replaying a stale empty result.
    if not content.strip():
        return None

    if session is not None:
        try:
            if cached is None:
                session.add(ScrapedPageCache(url=url, content=content))
            else:
                cached.content, cached.fetched_at = content, now
            session.commit()
        except Exception:
            session.rollback()

    return content
