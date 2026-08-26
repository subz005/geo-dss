# app/analysis.py
import streamlit as st

from pipeline.run_analysis import run_full_analysis
from reports.pdf_report import generate_pdf_report


def render_analysis_page(session):
    st.header("GEO Analysis")

    business_input = st.session_state.get("business_input")
    if business_input is None:
        st.info("Set up your business details on the Business Setup page first.")
        return

    st.write(f"Ready to analyze **{business_input['name']}**.")

    if st.button("Run Analysis"):
        with st.spinner("Scraping competitors, computing features, and querying Gemini..."):
            try:
                report = run_full_analysis(
                    business_name=business_input["name"],
                    sector=business_input["sector"],
                    url=business_input["url"],
                    description=business_input["description"],
                    keywords=business_input["keywords"],
                    queries=business_input["queries"],
                    session=session,
                )
            except Exception as exc:
                session.rollback()
                st.error(f"Analysis failed: {exc}")
                return

        st.session_state["last_report"] = report

    report = st.session_state.get("last_report")
    if report is None:
        return

    st.subheader(f"GEO Score: {report['geo_score']:.1f} / 100")
    st.write(report.get("visibility_explanation") or "No explanation available.")

    st.subheader("Score Breakdown")
    feature_rows = [r for r in report["explanation"] if r["feature"] != "baseline"]
    if feature_rows:
        st.caption(
            "Bars show each feature's log-odds contribution to the model's "
            "prediction, not GEO score points directly. Positive bars push the "
            "score up; negative bars pull it down."
        )
        st.bar_chart({row["feature"]: row["contribution"] for row in feature_rows[:8]})

    st.subheader("Recommendations (ranked by estimated impact)")
    for rec in report.get("recommendations") or []:
        st.write(f"- {rec['action']} (est. +{rec['estimated_uplift']:.1f} points)")

    st.subheader("Competitors Analyzed")
    st.write(", ".join(report.get("competitors") or []) or "None")

    pdf_bytes = generate_pdf_report(report)
    st.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name=f"{business_input['name']}_geo_report.pdf",
        mime="application/pdf",
    )
