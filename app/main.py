# app/main.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.about import render_about_page
from app.analysis import render_analysis_page
from app.business_setup import render_business_setup_page
from app.history import render_history_page
from app.simulator import render_simulator_page
from db.session import make_session_factory

st.set_page_config(page_title="GEO Decision Support System", layout="wide")


@st.cache_resource
def get_session():
    Session = make_session_factory()
    return Session()


def main():
    session = get_session()

    st.sidebar.title("GEO Decision Support System")
    page = st.sidebar.radio(
        "Navigate",
        ["Business Setup", "GEO Analysis", "History", "What-If Simulator", "About"],
    )

    if page == "Business Setup":
        render_business_setup_page(session)
    elif page == "GEO Analysis":
        render_analysis_page(session)
    elif page == "History":
        render_history_page(session)
    elif page == "What-If Simulator":
        render_simulator_page(session)
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
