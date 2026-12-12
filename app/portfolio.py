# app/portfolio.py
"""The Business-Centric Workspace home: a portfolio grid of the user's saved
businesses (score, category, trend sparkline) plus a "+ New Business" tile.
Clicking a business card sets session_state["active_business_id"] and enters
its workspace (see app/main.py); clicking the new-business tile sets
session_state["creating_business"] instead."""
import html

import streamlit as st

from app.report_view import CATEGORY_COLORS
from pipeline.business_repo import get_businesses_for_user
from pipeline.history import get_run_history
from pipeline.scoring import score_category

CARDS_PER_ROW = 3


def _one_line(raw_html: str) -> str:
    """Collapse a multi-line, indented HTML template into a single line —
    see app/report_view.py's _one_line for why this is necessary."""
    return " ".join(raw_html.split())


def _sparkline_svg(scores: list[float], color: str) -> str:
    """A minimal inline-SVG trend line across recent runs, oldest to newest.
    Returns "" for fewer than two points — a single dot isn't a trend."""
    if len(scores) < 2:
        return ""

    width, height, pad = 128, 28, 3
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    step = (width - 2 * pad) / (len(scores) - 1)
    points = []
    for i, value in enumerate(scores):
        x = pad + i * step
        y = pad + (1 - (value - lo) / span) * (height - 2 * pad)
        points.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(points)

    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<polyline points="{polyline}" fill="none" stroke="{color}" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


def _render_business_card(business, session) -> None:
    with st.container(border=True):
        st.markdown('<div class="geo-card-marker"></div>', unsafe_allow_html=True)
        history = get_run_history(business.id, session)

        if history:
            latest = history[0]
            category = score_category(latest["geo_score"])
            color = CATEGORY_COLORS.get(category, "#8D8C99")
            scores_chronological = [h["geo_score"] for h in reversed(history)]
            sparkline = _sparkline_svg(scores_chronological, color)
            run_word = "run" if len(history) == 1 else "runs"
            st.markdown(
                _one_line(
                    f"""
                    <div class="geo-portfolio-card">
                      <div class="head"><div class="name">{html.escape(business.name)}</div></div>
                      <div class="sector">{html.escape(business.sector)}</div>
                      <div class="score-row">
                        <span class="score-big" style="color:{color};">{latest['geo_score']:.0f}</span>
                        <span class="score-sub">/ 100 &middot; {html.escape(category)}</span>
                      </div>
                      <div class="geo-sparkline">{sparkline}</div>
                      <div class="score-sub">{len(history)} {run_word} tracked</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                _one_line(
                    f"""
                    <div class="geo-portfolio-card">
                      <div class="head"><div class="name">{html.escape(business.name)}</div></div>
                      <div class="sector">{html.escape(business.sector)}</div>
                      <div class="empty-state">No analysis runs yet — open it to run the first one.</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        if st.button("Open →", key=f"open_biz_{business.id}", use_container_width=True):
            st.session_state["active_business_id"] = business.id
            st.session_state.pop("creating_business", None)
            st.rerun()


def _render_new_business_card() -> None:
    with st.container(border=True):
        st.markdown('<div class="geo-new-card-marker"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="geo-new-card"><div class="plus">+</div><div>New Business</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Add Business", key="open_new_business", use_container_width=True):
            st.session_state["creating_business"] = True
            st.session_state.pop("active_business_id", None)
            st.rerun()


def render_portfolio(session, user_id: int) -> None:
    st.header("Your Businesses")
    st.caption("Open a business to see its workspace, or add a new one to start tracking it.")

    businesses = get_businesses_for_user(user_id, session)
    cards = list(businesses) + [None]  # None marks the trailing "+ New Business" tile
    rows = [cards[i : i + CARDS_PER_ROW] for i in range(0, len(cards), CARDS_PER_ROW)]

    for row in rows:
        columns = st.columns(CARDS_PER_ROW)
        for column, item in zip(columns, row):
            with column:
                if item is None:
                    _render_new_business_card()
                else:
                    _render_business_card(item, session)
