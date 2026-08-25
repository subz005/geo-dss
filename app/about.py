# app/about.py
import streamlit as st


def render_about_page():
    st.header("About")
    st.write(
        "This is an AI-based Generative Engine Optimization (GEO) Decision Support "
        "System. It evaluates a business's visibility in AI-generated recommendations, "
        "benchmarks it against competitors, and provides evidence-based recommendations "
        "to improve that visibility, backed by a supervised machine learning model "
        "trained on real query-response data rather than a hand-asserted scoring "
        "formula."
    )
    st.write(
        "Built as a Final Year Project for a B.Sc. Computer Science (Artificial "
        "Intelligence) degree."
    )
