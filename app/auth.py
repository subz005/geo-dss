# app/auth.py
import streamlit as st

from pipeline.auth import log_in, sign_up


def _one_line(raw_html: str) -> str:
    """Collapse a multi-line, indented HTML template into a single line —
    a blank/whitespace-only line ends Markdown's HTML block, and an indented
    line right after is then parsed as an escaped code block instead of raw
    HTML. See app/report_view.py's _one_line for the full explanation."""
    return " ".join(raw_html.split())


_HERO_FLOAT_STACK = """
<div class="geo-float-stack">
  <div class="geo-glass-card geo-card-gauge">
    <div class="geo-ring"><div class="geo-ring-hole"><b>65</b></div></div>
    <p>GEO score</p>
  </div>
  <div class="geo-glass-card geo-card-signal">
    <div class="geo-pulse"></div>
    <div><p>4 competitors</p><span>scanned just now</span></div>
  </div>
</div>
"""

_CHIPS = ["AI VISIBILITY SCORE", "COMPETITOR INTEL", "RANKED FIXES"]


def render_auth_gate(session) -> None:
    """Renders the login/sign-up form. On success, stores user_id/user_email/
    user_business_name in session_state so app/main.py knows to show the full
    app on the next rerun. Call this and `return` from main() when
    session_state has no user_id yet — nothing past this gate should render
    for a logged-out visitor."""
    chip_html = "".join(f'<div class="geo-chip">{chip}</div>' for chip in _CHIPS)
    st.markdown(
        _one_line(
            f"""
            <div class="geo-auth-marker"></div>
            <div class="geo-hero geo-fade-in">
              <div class="geo-wordmark"><span class="geo-dot"></span>geo.</div>
              <div style="display:flex; align-items:center; justify-content:space-between; gap:2rem; flex-wrap:wrap;">
                <div style="flex:1 1 320px;">
                  <h1>See your business the way AI assistants do</h1>
                  <p>ChatGPT, Gemini, and other AI assistants are recommending businesses to your
                  customers right now. Find out whether you're one of them — and exactly what to
                  fix if you're not.</p>
                  <div class="geo-chip-row">{chip_html}</div>
                </div>
                <div style="flex:1 1 260px; max-width:300px;">{_HERO_FLOAT_STACK}</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    _, card_col, _ = st.columns([1, 1.5, 1])
    with card_col:
        with st.container(border=True):
            st.markdown('<div class="geo-card-marker"></div>', unsafe_allow_html=True)
            login_tab, signup_tab = st.tabs(["Log In", "Sign Up"])

            with login_tab:
                with st.form("login_form"):
                    email = st.text_input("Email", key="login_email")
                    password = st.text_input("Password", type="password", key="login_password")
                    submitted = st.form_submit_button("Log In", type="primary", use_container_width=True)

                if submitted:
                    user = log_in(email, password, session)
                    if user is None:
                        st.error("Incorrect email or password.")
                    else:
                        st.session_state["user_id"] = user.id
                        st.session_state["user_email"] = user.email
                        st.session_state["user_business_name"] = user.business_name
                        st.rerun()

            with signup_tab:
                st.caption("Create an account to save your businesses and track results over time.")
                with st.form("signup_form"):
                    new_business_name = st.text_input(
                        "Business name", placeholder="e.g. DirectD", key="signup_business_name",
                        help="Shown in the sidebar once you're signed in.",
                    )
                    new_email = st.text_input("Email", key="signup_email")
                    new_password = st.text_input(
                        "Password", type="password", key="signup_password",
                        help="At least 8 characters.",
                    )
                    confirm_password = st.text_input(
                        "Confirm password", type="password", key="signup_confirm_password",
                    )
                    submitted = st.form_submit_button("Sign Up", type="primary", use_container_width=True)

                if submitted:
                    if new_password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            user = sign_up(new_email, new_password, new_business_name, session)
                        except ValueError as exc:
                            st.error(str(exc))
                        else:
                            st.session_state["user_id"] = user.id
                            st.session_state["user_email"] = user.email
                            st.session_state["user_business_name"] = user.business_name
                            st.rerun()
