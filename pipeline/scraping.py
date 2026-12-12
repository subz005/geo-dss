import re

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
STRIP_TAGS = ["script", "style", "header", "footer", "nav", "aside"]


def _clean_html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in STRIP_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    text = "\n".join(lines)
    return text[:MAX_CONTENT_CHARS]


def fetch_page(url: str, session: Session | None = None) -> str | None:
    # A URL typed without a scheme (e.g. "www.example.com" instead of
    # "https://www.example.com") makes requests.get() raise MissingSchema,
    # which the except clause below silently turns into None — indistinguishable
    # from a genuinely unreachable site. Normalizing here means a scheme-less
    # URL already saved from an earlier, unvalidated input (see
    # pipeline.business_repo.parse_custom_competitors) self-heals on its next
    # fetch rather than failing forever.
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url

    if session is not None:
        cached = session.query(ScrapedPageCache).filter_by(url=url).first()
        if cached is not None:
            return cached.content

    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Language": ACCEPT_LANGUAGE},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        content = _clean_html_to_text(response.text)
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
    # result and caching it would permanently lock in that empty scrape for
    # this URL, since the cache lookup above runs unconditionally before any
    # network call — a transient block would never be retried. Degrading to
    # None here, the same as a network failure, means the caller (and
    # pipeline.assemble.build_feature_vector's `if text` filter) treats a
    # blocked competitor exactly like an unreachable one, and a later run
    # gets a fresh attempt instead of replaying a stale empty result.
    if not content.strip():
        return None

    if session is not None:
        try:
            session.add(ScrapedPageCache(url=url, content=content))
            session.commit()
        except Exception:
            session.rollback()

    return content
