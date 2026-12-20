# app/business_setup.py
import streamlit as st

from pipeline.business_repo import save_business, update_business

SECTOR_OPTIONS = ["electronics", "cafes", "saas", "fashion"]


def render_new_business_form(session, user_id: int):
    """Full-page form for a brand-new business, shown when the portfolio's
    "+ New Business" tile is clicked. Returns the saved Business row the run
    it was submitted on (the caller enters its workspace), else None."""
    st.header("New Business")
    st.caption(
        "Add a business to analyze — you can add as many as you like, each keeps its own history."
    )

    if st.button("← Back to Businesses"):
        st.session_state.pop("creating_business", None)
        st.rerun()

    with st.form("new_business_form"):
        name = st.text_input("Business name *", placeholder="e.g. DirectD")
        sector = st.selectbox(
            "Sector", SECTOR_OPTIONS,
            help="The market your business competes in. This determines which competitors "
            "you're benchmarked against.",
        )
        url = st.text_input(
            "Website URL *", placeholder="https://www.example.com",
            help="Your business's homepage — this is the page that gets analyzed.",
        )
        description = st.text_area(
            "Business description",
            help="A short summary of what your business offers. Used to ground the AI-written "
            "recommendations in your context.",
        )
        keywords_raw = st.text_input(
            "Keywords (comma-separated)", placeholder="e.g. smartphone, gadgets, electronics",
            help="Terms customers associate with your business. Used to measure how well your "
            "content covers what you actually sell.",
        )
        queries_raw = st.text_area(
            "Consumer queries to test (one per line)", value=f"best {SECTOR_OPTIONS[0]} Malaysia",
            help="Natural questions a customer might ask an AI assistant, e.g. "
            '"best smartphone retailer Malaysia". Each one is simulated during analysis.',
        )
        custom_competitors_raw = st.text_area(
            "Competitors to compare against (optional, one per line: Name, URL)",
            placeholder="DirectD, https://directd.com.my",
            help="Businesses you specifically want benchmarked against, e.g. "
            '"DirectD, https://directd.com.my". Leave blank to use a curated set of '
            "competitors for your sector instead.",
        )
        st.caption("* Required")
        submitted = st.form_submit_button("Save", type="primary")

    if not submitted:
        return None

    name, url = name.strip(), url.strip()
    if not name or not url:
        st.error("Business name and website URL are required.")
        return None

    keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
    queries = [q.strip() for q in queries_raw.splitlines() if q.strip()]
    return save_business(
        user_id=user_id, name=name, sector=sector, url=url,
        description=description, keywords=keywords, queries=queries, session=session,
        custom_competitors_raw=custom_competitors_raw,
    )


def render_edit_business_form(business, session):
    """Inline edit form for the business already active in the workspace —
    no business picker, since the workspace already established which one.
    Returns the updated Business row on save, else None."""
    sector_index = SECTOR_OPTIONS.index(business.sector) if business.sector in SECTOR_OPTIONS else 0

    with st.form(f"edit_business_form_{business.id}"):
        name = st.text_input("Business name *", value=business.name)
        sector = st.selectbox("Sector", SECTOR_OPTIONS, index=sector_index)
        url = st.text_input("Website URL *", value=business.url)
        description = st.text_area("Business description", value=business.description)
        keywords_raw = st.text_input("Keywords (comma-separated)", value=business.keywords)
        queries_raw = st.text_area("Consumer queries to test (one per line)", value=business.queries)
        custom_competitors_raw = st.text_area(
            "Competitors to compare against (optional, one per line: Name, URL)",
            value=business.custom_competitors,
            help="Leave blank to use a curated set of competitors for your sector instead.",
        )
        st.caption("* Required")
        submitted = st.form_submit_button("Save Changes", type="primary")

    if not submitted:
        return None

    name, url = name.strip(), url.strip()
    if not name or not url:
        st.error("Business name and website URL are required.")
        return None

    keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
    queries = [q.strip() for q in queries_raw.splitlines() if q.strip()]
    return update_business(
        business_id=business.id, name=name, sector=sector, url=url,
        description=description, keywords=keywords, queries=queries, session=session,
        custom_competitors_raw=custom_competitors_raw,
    )
