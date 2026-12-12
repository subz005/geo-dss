# app/analysis.py
import streamlit as st

from app.report_view import render_report
from pipeline.run_analysis import run_full_analysis


def render_analysis_page(session, user_id: int):
    business_input = st.session_state.get("business_input")
    if business_input is None:
        st.info("Open a business from your portfolio first.")
        return

    st.caption(
        "This scrapes your competitors, computes your GEO Score, and asks an AI assistant "
        "for a written explanation and recommendations. It typically takes 1–2 minutes."
    )

    if st.button("Run Analysis", type="primary"):
        with st.status("Running GEO analysis…", expanded=True) as status:
            try:
                st.write("Scraping your site and competitor sites…")
                st.write("Computing GEO Score and competitor comparisons…")
                st.write("Generating AI-written explanation and recommendations…")
                report = run_full_analysis(
                    business_name=business_input["name"],
                    sector=business_input["sector"],
                    url=business_input["url"],
                    description=business_input["description"],
                    keywords=business_input["keywords"],
                    queries=business_input["queries"],
                    session=session,
                    business_id=business_input.get("business_id"),
                    user_id=user_id,
                    custom_competitors=business_input.get("custom_competitors"),
                )
            except Exception as exc:
                session.rollback()
                status.update(label="Analysis failed", state="error", expanded=True)
                st.error(
                    f"The analysis couldn't be completed: {exc}\n\n"
                    "This is usually temporary (a scraping or AI-service hiccup) — try again "
                    "in a moment."
                )
                return

            status.update(label="Analysis complete", state="complete", expanded=False)

        st.session_state["last_report"] = report

    report = st.session_state.get("last_report")
    # A report only belongs to the business it was run for. If the user has
    # since switched to a different saved business on the Setup page, showing
    # the old report here would misleadingly look like it belongs to the
    # newly selected one.
    if report is None or report.get("business_id") != business_input.get("business_id"):
        return

    st.divider()
    render_report(report, download_key_prefix="analysis")
