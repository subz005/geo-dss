# app/history.py
import streamlit as st

from pipeline.history import get_run_history


def render_history_page(session):
    st.header("History")

    report = st.session_state.get("last_report")
    if report is None or "business_id" not in report:
        st.info("Run an analysis first to see its history here.")
        return

    history = get_run_history(report["business_id"], session)
    if not history:
        st.write("No analysis runs found for this business yet.")
        return

    st.line_chart({"GEO Score": [h["geo_score"] for h in reversed(history)]})

    st.subheader("Past Runs")
    for h in history:
        st.write(f"Run {h['run_id']}: GEO Score {h['geo_score']:.1f} ({h['created_at']})")
