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
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_CONTENT_CHARS]


def fetch_page(url: str, session: Session | None = None) -> str | None:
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
    except requests.RequestException:
        return None

    content = _clean_html_to_text(response.text)

    if session is not None:
        session.add(ScrapedPageCache(url=url, content=content))
        session.commit()

    return content
