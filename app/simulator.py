# app/simulator.py
import streamlit as st

from pipeline.history import get_run_history, get_run_report
from pipeline.rescore import rescore_with_overrides


def render_simulator_page(session):
    st.caption(
        "Try out content changes before you make them — see how they'd move your GEO Score, "
        "based on the most recent analysis run for this business."
    )

    business_input = st.session_state.get("business_input")
    history = get_run_history(business_input["business_id"], session) if business_input else []
    report = get_run_report(history[0]["run_id"], session) if history else None
    if report is None:
        st.info("Run an analysis in the Run Analysis tab first to use the simulator.")
        return

    features = report.get("features")
    if not features:
        st.warning("Feature data not available for this run. Please re-run the analysis.")
        return

    st.subheader(f"Simulating for: {report.get('business_name', 'your business')}")

    current_words = int(features.get("word_count", 0))
    word_count = st.slider(
        "Word count", 0, max(2000, current_words), current_words,
        help="Total words of readable content on your page.",
    )
    faq_content = st.slider(
        "FAQ content confidence", 0.0, 1.0, float(features.get("faq_content", 0.0)),
        help="How clearly your page reads as FAQ-style question-and-answer content — "
        "AI assistants favor this format.",
    )
    keyword_coverage = st.slider(
        "Keyword coverage", 0.0, 1.0, float(features.get("keyword_coverage", 0.0)),
        help="The share of your target keywords that actually appear on your page.",
    )

    overrides = {
        "word_count": float(word_count),
        "faq_content": faq_content,
        "keyword_coverage": keyword_coverage,
    }

    new_score = rescore_with_overrides(features, overrides)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Current GEO Score", f"{report['geo_score']:.1f} / 100")
    with col2:
        st.metric(
            "Simulated GEO Score",
            f"{new_score:.1f} / 100",
            delta=f"{new_score - report['geo_score']:.1f}",
        )
    st.caption(
        "This is a what-if estimate using the same scoring formula as your GEO Score — it "
        "doesn't change your saved analysis or re-scrape your site."
    )
