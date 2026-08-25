# app/simulator.py
import streamlit as st

from pipeline.rescore import rescore_with_overrides


def render_simulator_page(session):
    st.header("What-If Simulator")

    report = st.session_state.get("last_report")
    if report is None:
        st.info("Run an analysis first to use the simulator.")
        return

    features = report.get("features")
    if not features:
        st.warning("Feature data not available for this run. Please re-run the analysis.")
        return

    st.write("Adjust hypothetical values below and see the GEO Score update instantly.")

    word_count = st.slider("Word count", 0, 2000, int(features.get("word_count", 0)))
    faq_content = st.slider(
        "FAQ content confidence", 0.0, 1.0, float(features.get("faq_content", 0.0))
    )
    keyword_coverage = st.slider(
        "Keyword coverage", 0.0, 1.0, float(features.get("keyword_coverage", 0.0))
    )

    overrides = {
        "word_count": float(word_count),
        "faq_content": faq_content,
        "keyword_coverage": keyword_coverage,
    }

    new_score = rescore_with_overrides(features, overrides)
    st.metric(
        "Simulated GEO Score",
        f"{new_score:.1f} / 100",
        delta=f"{new_score - report['geo_score']:.1f}",
    )
