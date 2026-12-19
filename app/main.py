# app/main.py
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.about import render_about_page
from app.analysis import render_analysis_page
from app.auth import render_auth_gate
from app.business_setup import render_edit_business_form, render_new_business_form
from app.history import render_history_page
from app.portfolio import render_portfolio
from app.report_view import CATEGORY_COLORS, render_report
from app.simulator import render_simulator_page
from app.theme import inject_theme_css
from db.models import Business
from db.session import make_session_factory
from pipeline.business_repo import business_to_input, delete_business
from pipeline.history import get_run_history, get_run_report
from pipeline.scoring import score_category

st.set_page_config(page_title="GEO Decision Support System", layout="wide")

# session_state keys that belong to a signed-in session (as opposed to
# widget-owned keys) — cleared together on log out so nothing from one
# account's session leaks into the next.
_SESSION_KEYS = (
    "user_id", "user_email", "user_business_name", "business_input", "last_report",
    "active_business_id", "creating_business", "show_about",
)


def _one_line(raw_html: str) -> str:
    """Collapse a multi-line, indented HTML template into a single line —
    see app/report_view.py's _one_line for why this is necessary."""
    return " ".join(raw_html.split())


@st.cache_resource
def get_session_factory():
    return make_session_factory()


def _render_delete_business(business: Business, session) -> None:
    """A two-step confirm so a single misclick can never delete a business —
    the destructive action only fires from the explicit confirmation button,
    never from the first click."""
    confirm_key = f"confirm_delete_business_{business.id}"
    with st.expander("Delete this business"):
        st.warning(
            f"This permanently deletes **{business.name}**, along with every "
            "saved analysis run and competitor tracked for it. This cannot be undone."
        )
        if st.session_state.get(confirm_key):
            st.error("Are you sure? This is permanent.")
            yes_col, no_col = st.columns(2)
            with yes_col:
                if st.button(
                    "Yes, delete permanently", key=f"confirm_yes_{business.id}", use_container_width=True
                ):
                    if delete_business(business.id, business.user_id, session):
                        for key in ("active_business_id", "business_input", "last_report"):
                            st.session_state.pop(key, None)
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
                    else:
                        st.error("Could not delete this business — it may have already been removed.")
            with no_col:
                if st.button("Cancel", key=f"confirm_no_{business.id}", use_container_width=True):
                    st.session_state.pop(confirm_key, None)
                    st.rerun()
        else:
            if st.button("Delete Business", key=f"delete_biz_{business.id}"):
                st.session_state[confirm_key] = True
                st.rerun()


def _render_overview_tab(business: Business, history: list[dict], session) -> None:
    with st.expander("Edit business details"):
        updated = render_edit_business_form(business, session)
        if updated is not None:
            st.session_state["business_input"] = business_to_input(updated)
            st.success("Saved.")
            st.rerun()

    _render_delete_business(business, session)

    if not history:
        st.info("No analysis runs yet — head to the Run Analysis tab to run your first one.")
        return

    latest_report = get_run_report(history[0]["run_id"], session)
    if latest_report is None:
        st.warning("Could not load the latest run's details.")
        return

    st.caption(f"Showing your most recent run ({history[0]['created_at']}). See History for past runs.")
    render_report(latest_report, download_key_prefix=f"overview_{business.id}")


def render_workspace(session, user_id: int, business_id: int) -> None:
    business = session.query(Business).filter_by(id=business_id, user_id=user_id).first()
    if business is None:
        # A stale or foreign id (e.g. a deleted business) — bounce back to
        # the portfolio instead of crashing on a None business.
        st.session_state.pop("active_business_id", None)
        st.rerun()
        return

    st.session_state["business_input"] = business_to_input(business)
    history = get_run_history(business_id, session)

    if history:
        category = score_category(history[0]["geo_score"])
        color = CATEGORY_COLORS.get(category, "#8D8C99")
        stats_html = (
            f'<div class="geo-workspace-score" style="color:{color};">{history[0]["geo_score"]:.1f}'
            f'<span style="color:var(--geo-text-muted);"> / 100 &middot; {html.escape(category)}</span></div>'
        )
    else:
        stats_html = '<div class="geo-workspace-score"><span>Not analyzed yet</span></div>'

    st.markdown(
        _one_line(
            f"""
            <div class="geo-workspace-header">
              <div class="geo-workspace-title">{html.escape(business.name)}
                <span class="sub">{html.escape(business.sector)}</span></div>
              <div class="geo-workspace-stats">{stats_html}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    overview_tab, analysis_tab, history_tab, simulator_tab = st.tabs(
        ["Overview", "Run Analysis", "History", "Simulator"]
    )
    with overview_tab:
        _render_overview_tab(business, history, session)
    with analysis_tab:
        render_analysis_page(session, user_id)
    with history_tab:
        render_history_page(session, business_id)
    with simulator_tab:
        render_simulator_page(session)


def main():
    # One database session per page load. Sharing one between visitors would
    # mix their transactions, and one failed save would break it for everyone.
    with get_session_factory()() as session:
        render_app(session)


def render_app(session) -> None:
    # Written unconditionally, even on the (sidebar-less) auth gate, so the
    # sidebar's own layout is established from the very first render rather
    # than only appearing once a business page first uses it. It's hidden via
    # CSS while the auth marker is present (see app/theme.py) so the login
    # page still reads full-bleed with no sidebar chrome.
    st.sidebar.markdown(
        '<div class="geo-wordmark" style="font-size:1.15rem; color:var(--geo-ink);">'
        '<span class="geo-dot"></span>geo.</div>',
        unsafe_allow_html=True,
    )

    inject_theme_css()

    if "user_id" not in st.session_state:
        render_auth_gate(session)
        return

    user_id = st.session_state["user_id"]
    account_label = st.session_state.get("user_business_name") or st.session_state.get("user_email", "")

    st.sidebar.caption(f"Signed in as **{account_label}**")

    if st.session_state.get("active_business_id") is not None:
        st.sidebar.divider()
        if st.sidebar.button("← All Businesses", use_container_width=True):
            for key in ("active_business_id", "business_input", "last_report"):
                st.session_state.pop(key, None)
            st.rerun()

    st.sidebar.divider()
    about_open = st.session_state.get("show_about", False)
    if st.sidebar.button("← Back" if about_open else "About", use_container_width=True):
        st.session_state["show_about"] = not about_open
        st.rerun()

    st.sidebar.divider()
    if st.sidebar.button("Log Out", use_container_width=True):
        for key in _SESSION_KEYS:
            st.session_state.pop(key, None)
        st.rerun()

    if st.session_state.get("show_about"):
        render_about_page()
        return

    if st.session_state.get("creating_business"):
        business = render_new_business_form(session, user_id)
        if business is not None:
            st.session_state["active_business_id"] = business.id
            st.session_state.pop("creating_business", None)
            st.rerun()
        return

    active_business_id = st.session_state.get("active_business_id")
    if active_business_id is None:
        render_portfolio(session, user_id)
        return

    render_workspace(session, user_id, active_business_id)


if __name__ == "__main__":
    main()
