"""Drives the real Streamlit app from sign-up to a saved report, without network, models or API keys."""
from pathlib import Path
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the database is created in the working directory
    for platform in ("GEMINI", "OPENAI", "ANTHROPIC", "PERPLEXITY", "GROQ"):
        monkeypatch.setenv(f"{platform}_API_KEY", "")
    signals = {"statistical_evidence": 0.2, "authority_citation": 0.2, "faq_content": 0.2}
    st.cache_resource.clear()
    with (
        patch("pipeline.assemble.classify_geo_signals", return_value=signals),
        patch("pipeline.assemble.query_content_alignment", return_value={"query_content_alignment": 0.5}),
    ):
        yield AppTest.from_file(APP, default_timeout=60)
    st.cache_resource.clear()


def press(app: AppTest, label: str) -> AppTest:
    next(b for b in app.button if b.label == label).click()
    app.run()
    assert not app.exception
    return app


def sign_up_with_a_business(app: AppTest) -> None:
    app.run()
    app.text_input(key="signup_business_name").input("Acme")
    app.text_input(key="signup_email").input("owner@example.com")
    for key in ("signup_password", "signup_confirm_password"):
        app.text_input(key=key).input("a long test password")
    press(app, "Sign Up")
    press(app, "Add Business")
    for label, value in (("Business name *", "Acme Cafe"), ("Website URL *", "https://acme.example")):
        next(t for t in app.text_input if t.label == label).input(value)
    press(app, "Save")


def test_from_sign_up_to_a_saved_report(app):
    sign_up_with_a_business(app)
    page = b"<p>" + b"We roast coffee and serve cakes every day. " * 270 + b"</p>"
    with patch("pipeline.scraping._get", return_value=(page, None)):
        press(app, "Run Analysis")
    assert not app.error
    assert "No AI answer" in [m.value for m in app.metric]

    press(app, "Log Out")
    app.text_input(key="login_email").input("owner@example.com")
    app.text_input(key="login_password").input("a long test password")
    press(app, "Log In")
    assert "Acme Cafe" in " ".join(m.value for m in app.markdown)

    press(app, "Open →")
    assert "Simulating for: Acme Cafe" in [s.value for s in app.subheader]
    words = next(s for s in app.slider if s.label == "Word count")
    assert words.max == words.value > 2000


def test_an_unreachable_site_is_explained(app):
    sign_up_with_a_business(app)
    with patch("pipeline.scraping.requests.get", side_effect=OSError("offline")):
        press(app, "Run Analysis")
    assert "could not be read" in app.error[0].value
