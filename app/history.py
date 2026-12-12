# app/history.py
import streamlit as st

from app.report_view import render_report
from pipeline.history import get_run_history, get_run_report


def render_history_page(session, business_id: int) -> None:
    """History for one business, already scoped by the workspace it's shown
    inside — no business picker here, unlike before this app was restructured
    around per-business workspaces."""
    history = get_run_history(business_id, session)
    if not history:
        st.write(
            "No analysis runs found for this business yet — run one from the Run Analysis "
            "tab to start tracking its score over time."
        )
        return

    latest, earliest = history[0], history[-1]
    if len(history) > 1:
        col1, col2 = st.columns(2)
        col1.metric("Latest GEO Score", f"{latest['geo_score']:.1f} / 100")
        col2.metric(
            "Change Since First Run",
            f"{latest['geo_score']:.1f} / 100",
            delta=f"{latest['geo_score'] - earliest['geo_score']:.1f}",
        )

    st.line_chart({"GEO Score": [h["geo_score"] for h in reversed(history)]})

    st.subheader("Past Runs")
    # history is ordered latest-first (see get_run_history), so the run at
    # index i is this business's (total - i)th run — h["run_id"] is the raw
    # database primary key, shared across every business, and would show
    # something like "Run 27" for a business's very first run.
    total_runs = len(history)
    run_options = {
        f"Run {total_runs - i}: GEO Score {h['geo_score']:.1f} ({h['created_at']})": h["run_id"]
        for i, h in enumerate(history)
    }
    selected_run_label = st.selectbox("Select a run to view its full details", list(run_options.keys()))
    selected_run_id = run_options[selected_run_label]

    selected_report = get_run_report(selected_run_id, session)
    if selected_report is None:
        st.warning("Could not load details for this run.")
        return

    st.divider()
    render_report(selected_report, download_key_prefix=f"history_{selected_run_id}")
