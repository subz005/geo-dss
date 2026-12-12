# app/about.py
import streamlit as st


def render_about_page():
    st.header("About")
    st.write(
        "More and more customers ask AI assistants like ChatGPT and Gemini for "
        "recommendations before they ever visit a search engine. This tool tells you "
        "whether your business shows up in those recommendations, how you compare to "
        "your competitors, and what to change to improve your chances."
    )

    st.subheader("What you get")
    st.markdown(
        "- **GEO Score** — a 0–100 measure of how likely AI assistants are to recommend you\n"
        "- **Competitor comparison** — who gets mentioned more often than you, and why\n"
        "- **Ranked recommendations** — concrete changes, ordered by expected impact\n"
        "- **History tracking** — see whether your score improves after you act on advice\n"
        "- **Shareable PDF reports** — for your team, management, or clients"
    )

    with st.expander("How it works, for the technically curious"):
        st.write(
            "The GEO Score combines three machine learning techniques run at inference "
            "time — TF-IDF fit per-business, zero-shot NLI classification, and "
            "sentence-transformer semantic similarity — through a transparent, "
            "fixed-weight scoring formula. Nothing here is a black box: every component "
            "score and its weight is shown on the GEO Analysis page."
        )

    st.divider()
    st.caption(
        "Built as a Final Year Project for a B.Sc. Computer Science (Artificial "
        "Intelligence) degree."
    )
