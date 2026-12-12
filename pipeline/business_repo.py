# pipeline/business_repo.py
from db.models import Business


def parse_custom_competitors(raw: str) -> list[dict]:
    """One 'Name, URL' pair per line -> [{"name": ..., "url": ...}, ...].
    Splits on the first comma only, since a URL never contains one but a
    business name theoretically could. A line with no comma is skipped
    rather than raising, matching the forgiving style keywords/queries
    parsing already uses elsewhere in this form."""
    competitors = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        name, url = line.split(",", 1)
        name, url = name.strip(), url.strip()
        if name and url:
            if not url.lower().startswith(("http://", "https://")):
                url = "https://" + url
            competitors.append({"name": name, "url": url})
    return competitors


def get_businesses_for_user(user_id: int, session) -> list[Business]:
    return (
        session.query(Business)
        .filter_by(user_id=user_id)
        .order_by(Business.created_at.desc())
        .all()
    )


def save_business(
    user_id: int,
    name: str,
    sector: str,
    url: str,
    description: str,
    keywords: list[str],
    queries: list[str],
    session,
    custom_competitors_raw: str = "",
) -> Business:
    """Create or update this user's business by (name, url). Called from the
    Business Setup form so the business — and its keywords/queries — are
    immediately visible next time this account logs in, without requiring an
    analysis run first."""
    business = session.query(Business).filter_by(user_id=user_id, name=name, url=url).first()
    if business is None:
        business = Business(user_id=user_id, name=name, url=url)
        session.add(business)

    business.sector = sector
    business.description = description
    business.keywords = ",".join(keywords)
    business.queries = "\n".join(queries)
    business.custom_competitors = custom_competitors_raw
    session.commit()
    return business


def update_business(
    business_id: int,
    name: str,
    sector: str,
    url: str,
    description: str,
    keywords: list[str],
    queries: list[str],
    session,
    custom_competitors_raw: str = "",
) -> Business:
    """Update an existing business by id — unlike save_business, this matches
    on the row's own id rather than (name, url), so renaming a business (or
    changing its URL) while editing updates the same row instead of silently
    creating a second one."""
    business = session.query(Business).filter_by(id=business_id).first()
    if business is None:
        raise ValueError(f"No business found with id {business_id}")

    business.name = name
    business.sector = sector
    business.url = url
    business.description = description
    business.keywords = ",".join(keywords)
    business.queries = "\n".join(queries)
    business.custom_competitors = custom_competitors_raw
    session.commit()
    return business


def delete_business(business_id: int, user_id: int, session) -> bool:
    """Deletes a business and, via the cascade="all, delete-orphan" relationships
    on db.models.Business, every Competitor and Run row that belongs to it.
    Scoped to user_id so one account can never delete another's business (same
    isolation guarantee as get_businesses_for_user). Returns False without
    deleting anything for a missing or foreign id, so a caller can check the
    result instead of assuming the delete happened before updating its own
    session_state."""
    business = session.query(Business).filter_by(id=business_id, user_id=user_id).first()
    if business is None:
        return False
    session.delete(business)
    session.commit()
    return True


def business_to_input(business: Business) -> dict:
    """Convert a stored Business row into the session_state["business_input"]
    shape the rest of the app (analysis, simulator) expects."""
    return {
        "business_id": business.id,
        "name": business.name,
        "sector": business.sector,
        "url": business.url,
        "description": business.description,
        "keywords": [k.strip() for k in business.keywords.split(",") if k.strip()],
        "queries": [q.strip() for q in business.queries.split("\n") if q.strip()],
        "custom_competitors_raw": business.custom_competitors,
        "custom_competitors": parse_custom_competitors(business.custom_competitors),
    }
