# app/theme.py
"""CSS polish layered on top of the Streamlit theme in .streamlit/config.toml.

Two kinds of rules live here:
1. Selectors on documented, stable Streamlit testids (stButton, stMetric,
   stDataFrame, stExpander, stSidebar, ...) — safe across Streamlit version
   bumps, since these are part of Streamlit's public testing surface.
2. Rules for the `.geo-*` classes used by custom HTML components this app
   renders itself (app/report_view.py, app/auth.py, app/portfolio.py) via
   st.markdown. Those elements are markup this app fully controls, so their
   styling here is not dependent on any Streamlit internal (auto-generated)
   class name — the one thing worth avoiding, since those change across
   Streamlit releases.

Design direction: "Night Ops" — the whole app, not just the sign-in page,
runs on the dark, gradient-driven "signal" palette now. reports/pdf_report.py
intentionally keeps its own light, printable palette (a PDF meant to be
shared or printed shouldn't force a dark background) — its CATEGORY_COLORS
no longer needs to match this file's brighter dark-mode variants pixel for
pixel, just mean the same thing in the same order.
"""
import streamlit as st

_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<style>
:root {
    --geo-bg: #0C0D12;
    --geo-panel: #15161F;
    --geo-panel-raised: #1C1E29;
    --geo-accent: #B457E8;
    --geo-accent-soft: rgba(180,87,232,0.16);
    --geo-ink: #F1F0F5;
    --geo-light-band: #1C1E29;
    --geo-border: rgba(255,255,255,0.09);
    --geo-text-muted: #8D8C99;
    --geo-excellent: #3FCB86;
    --geo-excellent-soft: rgba(63,203,134,0.14);
    --geo-good: #4FA8E0;
    --geo-average: #EFBB4E;
    --geo-average-soft: rgba(239,187,78,0.14);
    --geo-below-average: #F0924E;
    --geo-poor: #F0605A;
    --geo-signal-1: #FF6E5C;
    --geo-signal-2: #B457E8;
    --geo-signal-3: #4F6BF0;
    --geo-dark-bg: #0C0D12;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    font-family: 'Inter', -apple-system, sans-serif;
}
h1, h2, h3,
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
    font-family: 'Bricolage Grotesque', sans-serif;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* --- Native Streamlit widgets: subtle motion on stable testids --- */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    border-radius: 8px;
    font-weight: 600;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(180, 87, 232, 0.22);
}
.stButton > button:active,
.stFormSubmitButton > button:active,
.stDownloadButton > button:active {
    transform: translateY(0);
}
/* Primary buttons (Log In, Sign Up, Save, Run Analysis) carry the signal
   gradient — the one place outside the landing hero it's allowed to appear,
   since a primary CTA is a landing-hero-like moment of its own. */
button[kind="primary"], button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(120deg, var(--geo-signal-1), var(--geo-signal-2) 55%, var(--geo-signal-3)) !important;
    border: none !important;
    color: #17111C !important;
}

[data-testid="stMetric"] {
    background: var(--geo-panel);
    border: 1px solid var(--geo-border);
    border-radius: 10px;
    padding: 0.9rem 1rem 0.7rem;
    transition: box-shadow 0.15s ease, transform 0.15s ease;
}
[data-testid="stMetric"]:hover {
    box-shadow: 0 4px 16px rgba(180, 87, 232, 0.14);
    transform: translateY(-2px);
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}
[data-testid="stMetricLabel"] {
    font-weight: 500;
    color: var(--geo-text-muted);
}

[data-testid="stDataFrame"] {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--geo-border);
}

[data-testid="stExpander"] {
    border-radius: 8px;
    border: 1px solid var(--geo-border) !important;
    background: var(--geo-panel);
    transition: border-color 0.15s ease;
}
[data-testid="stExpander"]:hover {
    border-color: var(--geo-accent) !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid var(--geo-border);
}
[data-testid="stSidebar"] h1 {
    font-size: 1.25rem;
}
[data-testid="stSidebar"] label {
    transition: color 0.12s ease;
}

/* Text inputs, text areas, and selectboxes render their own border the same
   colour as their own fill (a React-Aria default this theme never
   overrode), so on a boxed card sharing that same panel colour — the
   login/sign-up card in particular — a field is fully invisible until
   Streamlit's focus ring appears. An explicit, visible-at-rest border and a
   background one step lighter than the surrounding panel fixes this on
   every page, boxed card or not; the focus-within state gets a matching
   accent ring instead of relying on Streamlit's own default. */
[data-testid="stTextInputRootElement"],
[data-testid="stTextAreaRootElement"],
[data-testid="stSelectbox"] .react-aria-ComboBox > div {
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    background: var(--geo-panel-raised) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within,
[data-testid="stSelectbox"] .react-aria-ComboBox > div:focus-within {
    border-color: var(--geo-accent) !important;
    box-shadow: 0 0 0 3px var(--geo-accent-soft) !important;
}

/* --- Custom components (app/report_view.py, app/auth.py, app/portfolio.py) --- */

@keyframes geo-fade-in {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}
.geo-fade-in {
    animation: geo-fade-in 0.35s ease-out;
}

.geo-wordmark {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    gap: 7px;
}
.geo-wordmark .geo-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: linear-gradient(135deg, var(--geo-signal-1), var(--geo-signal-3));
    flex: none;
}

/* The auth page (app/auth.py) layers extra radial glows on top of the app's
   own (now permanently dark) background — the marker div it renders lets us
   reach the real page-background element (stApp) via :has(), the same
   technique used below for boxed cards. */
[data-testid="stApp"]:has(.geo-auth-marker) {
    background:
        radial-gradient(120% 90% at 82% -10%, rgba(180,87,232,0.35), transparent 55%),
        radial-gradient(80% 70% at 100% 10%, rgba(79,107,240,0.30), transparent 60%),
        var(--geo-dark-bg) !important;
}
/* The sidebar has to be written to on every run (see app/main.py) so
   Streamlit mounts its container from the very first render, but the auth
   page's own design has no sidebar chrome — hide it only while the auth
   marker is present. */
[data-testid="stApp"]:has(.geo-auth-marker) [data-testid="stSidebar"] {
    display: none;
}

.geo-hero {
    position: relative;
    padding: 0.5rem 0 2.75rem;
    color: #F3F1EC;
}
.geo-hero .geo-wordmark {
    color: #F3F1EC;
    margin-bottom: 1.6rem;
}
.geo-hero h1 {
    color: #FBFAF8;
    margin: 0 0 0.6rem 0;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.12;
}
.geo-hero p {
    color: #B7B3C4;
    margin: 0;
    max-width: 620px;
    font-size: 1.02rem;
    line-height: 1.55;
}
.geo-chip-row {
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
    margin-top: 1.5rem;
    position: relative;
    z-index: 2;
}
.geo-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #C9C6D6;
    border: 1px solid rgba(243,241,236,0.16);
    border-radius: 999px;
    padding: 0.4rem 0.75rem;
    background: rgba(255,255,255,0.04);
}

.geo-float-stack {
    position: relative;
    height: 190px;
}
.geo-glass-card {
    position: absolute;
    border-radius: 16px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.14);
    backdrop-filter: blur(16px);
    box-shadow: 0 22px 50px -18px rgba(0,0,0,0.5);
}
.geo-card-gauge {
    width: 176px;
    padding: 1rem 1.1rem;
    top: 0;
    right: 6px;
    transform: rotate(3deg);
    text-align: center;
}
.geo-card-gauge .geo-ring {
    width: 74px; height: 74px; border-radius: 50%;
    margin: 0 auto 0.55rem;
    display: flex; align-items: center; justify-content: center;
    background: conic-gradient(var(--geo-signal-1) 0deg, var(--geo-signal-2) 130deg, var(--geo-signal-3) 234deg, rgba(255,255,255,0.1) 234deg 360deg);
}
.geo-card-gauge .geo-ring-hole {
    width: 58px; height: 58px; border-radius: 50%;
    background: #17131F;
    display: flex; align-items: center; justify-content: center;
}
.geo-card-gauge .geo-ring-hole b {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 18px;
    color: #fff;
}
.geo-card-gauge p {
    margin: 0;
    font-size: 9.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #9E9AAC;
}
.geo-card-signal {
    width: 148px;
    padding: 0.65rem 0.8rem;
    bottom: 4px;
    left: 0;
    transform: rotate(-4deg);
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.geo-card-signal .geo-pulse {
    width: 26px; height: 26px; border-radius: 8px;
    background: linear-gradient(135deg, var(--geo-signal-2), var(--geo-signal-3));
    flex: none;
}
.geo-card-signal p { margin: 0; font-size: 11px; color: #fff; font-weight: 600; }
.geo-card-signal span { font-size: 9.5px; color: #A8A4B8; }

/* st.container(border=True) has no stable testid of its own to style
   directly, so a hidden marker element placed as its first child lets us
   reach the actual bordered wrapper via :has() and turn it into a proper
   raised "boxed card" that stands out from the app background — used for
   the login/sign-up card, per-query cards, and head-to-head comparison. */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .geo-card-marker) {
    background: var(--geo-panel);
    border: 1px solid var(--geo-border) !important;
    border-radius: 16px !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
}

.geo-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.4rem 0.9rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.95rem;
}

.geo-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    border-radius: 8px;
    padding: 0.55rem 0.9rem;
    font-size: 0.88rem;
    font-weight: 600;
    width: 100%;
    box-sizing: border-box;
}
.geo-badge-strength {
    background: rgba(63, 203, 134, 0.12);
    color: var(--geo-excellent);
    border: 1px solid rgba(63, 203, 134, 0.3);
}
.geo-badge-opportunity {
    background: rgba(240, 146, 78, 0.12);
    color: var(--geo-below-average);
    border: 1px solid rgba(240, 146, 78, 0.3);
}

.geo-rec-card {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    background: var(--geo-panel);
    border: 1px solid var(--geo-border);
    border-left: 4px solid var(--geo-accent);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.geo-rec-card:hover {
    transform: translateX(2px);
    box-shadow: 0 4px 16px rgba(180, 87, 232, 0.16);
}
.geo-rec-rank {
    flex: 0 0 auto;
    width: 1.6rem;
    height: 1.6rem;
    border-radius: 50%;
    background: var(--geo-accent-soft);
    color: var(--geo-accent);
    font-weight: 700;
    font-size: 0.82rem;
    display: flex;
    align-items: center;
    justify-content: center;
}
.geo-rec-text {
    flex: 1 1 auto;
    color: var(--geo-ink);
    font-size: 0.93rem;
    line-height: 1.4;
}
.geo-rec-impact {
    flex: 0 0 auto;
    font-family: 'JetBrains Mono', monospace;
    background: var(--geo-accent-soft);
    color: var(--geo-accent);
    font-weight: 700;
    font-size: 0.8rem;
    border-radius: 6px;
    padding: 0.2rem 0.5rem;
    white-space: nowrap;
}

.geo-compare-row {
    margin-bottom: 0.55rem;
}
.geo-compare-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    color: var(--geo-text-muted);
    margin-bottom: 0.2rem;
}
.geo-compare-track {
    display: flex;
    align-items: center;
    gap: 0.4rem;
}
.geo-compare-bar-bg {
    flex: 1 1 auto;
    background: var(--geo-panel-raised);
    border-radius: 5px;
    height: 10px;
    overflow: hidden;
}
.geo-compare-bar-fill {
    height: 100%;
    border-radius: 5px;
    transition: width 0.5s ease-out, filter 0.15s ease;
}
/* Hoverable comparison bars: a plain-language, computed delta ("312 fewer
   words than Senheng") shows on hover via the title-like .geo-hint pattern —
   a real CSS tooltip instead of the browser's plain title="" box, so it
   matches the rest of the UI. */
.geo-hint {
    position: relative;
    cursor: help;
}
.geo-hint:hover .geo-compare-bar-fill,
.geo-hint:hover .geo-hint-fill {
    filter: brightness(1.18);
}
.geo-hint::after {
    content: attr(data-hint);
    position: absolute;
    left: 50%;
    bottom: calc(100% + 8px);
    transform: translateX(-50%) translateY(4px);
    background: #05060A;
    color: var(--geo-ink);
    border: 1px solid var(--geo-border);
    font-size: 0.74rem;
    font-family: 'Inter', sans-serif;
    font-weight: 500;
    padding: 0.4rem 0.65rem;
    border-radius: 7px;
    white-space: nowrap;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.12s ease, transform 0.12s ease;
    z-index: 5;
    box-shadow: 0 8px 20px rgba(0,0,0,0.4);
}
.geo-hint:hover::after {
    opacity: 1;
    transform: translateX(-50%) translateY(0);
}

/* --- Score breakdown: click-to-reveal rows (app/report_view.py) ---
   Native <details>/<summary> instead of st.expander — the toggle is instant
   (no server round-trip) and each bar owns its own explanation, so "what
   does this component mean" is answered right where you're looking instead
   of one shared expander for all five. */
.geo-score-row {
    border-bottom: 1px solid var(--geo-border);
    padding: 0.5rem 0;
}
.geo-score-row summary {
    display: grid;
    grid-template-columns: 160px 1fr 70px 18px;
    align-items: center;
    gap: 0.8rem;
    cursor: pointer;
    list-style: none;
    font-size: 0.85rem;
    color: var(--geo-ink);
}
.geo-score-row summary::-webkit-details-marker { display: none; }
.geo-score-row summary::after {
    content: "+";
    font-family: 'JetBrains Mono', monospace;
    color: var(--geo-text-muted);
    text-align: center;
    transition: transform 0.15s ease;
}
.geo-score-row[open] summary::after { transform: rotate(45deg); }
.geo-score-track {
    background: var(--geo-panel-raised);
    border-radius: 5px;
    height: 10px;
    overflow: hidden;
}
.geo-score-fill {
    height: 100%;
    border-radius: 5px;
    background: linear-gradient(90deg, var(--geo-signal-1), var(--geo-signal-2) 55%, var(--geo-signal-3));
}
.geo-score-row .geo-score-val {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    text-align: right;
    color: var(--geo-ink);
}
.geo-score-explain {
    margin: 0.6rem 0 0.1rem;
    padding-left: calc(160px + 0.8rem);
    color: var(--geo-text-muted);
    font-size: 0.82rem;
    line-height: 1.5;
}

/* --- Business Portfolio (app/portfolio.py) --- */
.geo-portfolio-card {
    height: 100%;
}
.geo-portfolio-card .head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.5rem;
    margin-bottom: 0.2rem;
}
.geo-portfolio-card .name {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--geo-ink);
}
.geo-portfolio-card .sector {
    font-size: 0.78rem;
    color: var(--geo-text-muted);
    margin-bottom: 0.9rem;
}
.geo-portfolio-card .score-row {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
}
.geo-portfolio-card .score-big {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 1.8rem;
    color: var(--geo-ink);
}
.geo-portfolio-card .score-sub {
    font-size: 0.78rem;
    color: var(--geo-text-muted);
}
.geo-portfolio-card .empty-state {
    color: var(--geo-text-muted);
    font-size: 0.85rem;
    padding: 0.6rem 0 0.2rem;
}
.geo-sparkline {
    margin: 0.4rem 0 0.2rem;
    line-height: 0;
}
.geo-new-card {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    height: 100%;
    min-height: 148px;
    color: var(--geo-text-muted);
    gap: 0.4rem;
}
.geo-new-card .plus {
    font-size: 1.6rem;
    font-family: 'JetBrains Mono', monospace;
    background: var(--geo-accent-soft);
    color: var(--geo-accent);
    width: 2.4rem;
    height: 2.4rem;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .geo-new-card-marker) {
    border: 1.5px dashed var(--geo-border) !important;
    border-radius: 16px !important;
    background: transparent !important;
    box-shadow: none !important;
    transition: border-color 0.15s ease;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .geo-new-card-marker):hover {
    border-color: var(--geo-accent) !important;
}

/* --- Business Workspace header (app/main.py) --- */
.geo-workspace-header {
    position: sticky;
    top: 0;
    z-index: 8;
    background: var(--geo-bg);
    border-bottom: 1px solid var(--geo-border);
    padding: 0.9rem 0 1rem;
    margin: -1rem 0 1.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.8rem;
}
.geo-workspace-title {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 700;
    font-size: 1.3rem;
    color: var(--geo-ink);
    display: flex;
    align-items: baseline;
    gap: 0.7rem;
}
.geo-workspace-title .sub {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--geo-text-muted);
    font-family: 'Inter', sans-serif;
}
.geo-workspace-stats {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}
.geo-workspace-score {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 1.15rem;
    color: var(--geo-ink);
}
.geo-workspace-score span {
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--geo-text-muted);
}
</style>
"""


def inject_theme_css() -> None:
    # A blank line inside a multi-line HTML/CSS block ends Markdown's HTML
    # block parsing partway through — the rest renders as literal visible
    # text instead of being hidden inside <style>. Flattening to one line
    # (safe for CSS, which isn't newline-sensitive) avoids that entirely.
    # See app/report_view.py's _one_line for the full explanation.
    st.markdown(" ".join(_CSS.split()), unsafe_allow_html=True)
