# app/business_setup.py
import streamlit as st


def render_business_setup_page(session):
    st.header("Business Setup")
    st.write("Enter your business details to prepare a GEO visibility analysis.")

    with st.form("business_setup_form"):
        name = st.text_input("Business name")
        sector = st.selectbox("Sector", ["electronics", "cafes", "saas", "fashion"])
        url = st.text_input("Website URL")
        description = st.text_area("Business description")
        keywords_raw = st.text_input("Keywords (comma-separated)")
        queries_raw = st.text_area(
            "Consumer queries to test (one per line)",
            value=f"best {sector} Malaysia" if sector else "",
        )
        submitted = st.form_submit_button("Save business details")

    if submitted:
        if not name or not url:
            st.error("Business name and website URL are required.")
            return

        keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
        queries = [q.strip() for q in queries_raw.splitlines() if q.strip()]

        st.session_state["business_input"] = {
            "name": name,
            "sector": sector,
            "url": url,
            "description": description,
            "keywords": keywords,
            "queries": queries,
        }
        st.success(f"Saved. Go to the GEO Analysis page to run the analysis for {name}.")
