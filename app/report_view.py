# app/report_view.py
import html
import uuid

import streamlit as st

from reports.pdf_report import generate_pdf_report

# Brighter than reports/pdf_report.py's CATEGORY_COLORS, which stays on a
# light, printable palette on purpose — these are tuned to read clearly
# against this app's dark "Night Ops" background instead. Same five
# categories in the same order, so a category still means the same thing
# everywhere, just not the same literal hex.
CATEGORY_COLORS = {
    "Excellent": "#3FCB86",
    "Good": "#4FA8E0",
    "Average": "#EFBB4E",
    "Below Average": "#F0924E",
    "Poor": "#F0605A",
}

def _one_line(raw_html: str) -> str:
    """Collapse a multi-line, indented HTML template into a single line.

    Markdown treats a blank (or whitespace-only) line as the end of an HTML
    block, and a 4-space-indented line that follows one as an indented code
    block (rendered as literal, escaped text) — both of which are easy to
    trigger by accident when concatenating multiple indented f-string HTML
    fragments before handing them to st.markdown(unsafe_allow_html=True).
    Flattening to one line sidesteps both failure modes entirely."""
    return " ".join(raw_html.split())


# One plain-language line per scoring component, keyed by the stable
# "feature" id from pipeline.explainability (same 5 components pipeline.scoring
# always computes) — purely explanatory text, no effect on the underlying score.
COMPONENT_EXPLANATIONS = {
    "content_volume": "How much substantive content your site has. Thin pages give AI assistants little to work with.",
    "keyword_coverage": "How many of your target keywords appear on your site, and how distinctive they are versus competitors.",
    "keyword_density": "Whether your keyword usage looks natural — too sparse and you're invisible, too dense and it looks like spam.",
    "content_structure": "Readability, structure, and whether your content includes the things AI assistants favor: stats, cited sources, and FAQs.",
    "competitive_edge": "How your site stacks up against competitors on topical relevance and matching what customers actually search for.",
}


def _score_gauge_html(score: float) -> str:
    """A ring gauge for the GEO Score, built as inline SVG (no chart library
    needed). Animates its fill in once on render via a per-instance CSS
    keyframe — a real library would need a JS animation loop for the same
    effect; a scoped @keyframes rule does it in pure CSS.

    Drawn with the full signal gradient (coral → violet → blue), regardless
    of category — category (good/needs-work) is communicated separately by
    the colored pill next to it, so the ring reads as "this is your score"
    rather than a status light."""
    radius = 58
    circumference = 2 * 3.14159265 * radius
    fraction = max(0.0, min(1.0, score / 100.0))
    target_offset = circumference * (1 - fraction)
    anim_name = f"geo-gauge-{uuid.uuid4().hex[:8]}"

    return f"""
    <div style="display:flex; align-items:center; justify-content:center;">
      <svg width="150" height="150" viewBox="0 0 150 150">
        <defs>
          <linearGradient id="{anim_name}-grad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#FF6E5C"/>
            <stop offset="55%" stop-color="#B457E8"/>
            <stop offset="100%" stop-color="#4F6BF0"/>
          </linearGradient>
        </defs>
        <style>
          @keyframes {anim_name} {{
            from {{ stroke-dashoffset: {circumference:.2f}; }}
            to {{ stroke-dashoffset: {target_offset:.2f}; }}
          }}
          .{anim_name}-ring {{
            animation: {anim_name} 1s ease-out forwards;
          }}
        </style>
        <circle cx="75" cy="75" r="{radius}" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="14"/>
        <circle class="{anim_name}-ring" cx="75" cy="75" r="{radius}" fill="none" stroke="url(#{anim_name}-grad)"
          stroke-width="14" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{circumference:.2f}"
          stroke-linecap="round" transform="rotate(-90 75 75)"/>
        <text x="75" y="72" text-anchor="middle" font-size="30" font-weight="700" font-family="'JetBrains Mono', monospace" fill="#F1F0F5">{score:.0f}</text>
        <text x="75" y="93" text-anchor="middle" font-size="12" fill="#8D8C99">/ 100</text>
      </svg>
    </div>
    """


def _render_score_header(report: dict) -> None:
    geo_score = report.get("geo_score")
    category = report.get("category")
    visibility_estimate = report.get("ai_visibility_estimate")

    gauge_col, metrics_col = st.columns([1, 2])
    with gauge_col:
        if geo_score is not None:
            st.markdown(_one_line(_score_gauge_html(geo_score)), unsafe_allow_html=True)
        st.caption("How likely AI assistants are to recommend your business, on a 0–100 scale.")

    with metrics_col:
        m1, m2 = st.columns(2)
        with m1:
            category_color = CATEGORY_COLORS.get(category, "#6E6C7C")
            st.markdown(
                '<div style="font-size:0.8rem; font-weight:500; color:var(--geo-text-muted); '
                'margin-bottom:0.4rem;">Category</div>'
                f'<div class="geo-pill" style="background:{category_color}26; color:{category_color};">'
                f'{html.escape(category or "N/A")}</div>',
                unsafe_allow_html=True,
            )
            st.caption("Excellent, Good, Average, Below Average, or Poor.")
        with m2:
            st.metric(
                "AI Visibility Estimate",
                f"{visibility_estimate:.1f} / 10" if visibility_estimate is not None else "N/A",
            )
            st.caption("A 0–10 read on how visible your content is to AI search specifically.")

        feature_rows = report.get("explanation") or []
        if feature_rows:
            strongest = max(feature_rows, key=lambda r: r.get("component_score", 0))
            weakest = min(feature_rows, key=lambda r: r.get("component_score", 0))
            b1, b2 = st.columns(2)
            with b1:
                st.markdown(
                    f'<div class="geo-badge geo-badge-strength">Strength: '
                    f'{html.escape(strongest.get("label", ""))}</div>',
                    unsafe_allow_html=True,
                )
            with b2:
                st.markdown(
                    f'<div class="geo-badge geo-badge-opportunity">Opportunity: '
                    f'{html.escape(weakest.get("label", ""))}</div>',
                    unsafe_allow_html=True,
                )


def _render_score_breakdown(report: dict) -> None:
    feature_rows = report.get("explanation") or []
    if not feature_rows:
        return

    st.subheader("Score Breakdown")
    st.caption(
        "Each component's contribution in GEO score points (its score × its fixed weight). "
        "All five bars sum exactly to the GEO Score above. Click a bar to see what it means."
    )

    max_contribution = max((row.get("contribution", 0.0) for row in feature_rows), default=0.0) or 1.0
    rows_html = []
    for row in feature_rows:
        feature_key = row.get("feature", "")
        label = html.escape(row.get("label", feature_key))
        weight = row.get("weight")
        component_score = row.get("component_score")
        contribution = row.get("contribution", 0.0)
        pct = max(contribution / max_contribution * 100, 3)
        explanation = COMPONENT_EXPLANATIONS.get(feature_key, "")
        detail_bits = [explanation] if explanation else []
        if component_score is not None:
            detail_bits.append(f"Currently at {component_score:.0%}")
        if weight is not None:
            detail_bits.append(f"weighted {weight:.0f}% of your GEO Score")
        detail_text = html.escape(" — ".join(detail_bits)) if detail_bits else ""
        rows_html.append(
            f"""
            <details class="geo-score-row">
              <summary>
                <span>{label}</span>
                <div class="geo-score-track"><div class="geo-score-fill" style="width:{pct:.0f}%;"></div></div>
                <span class="geo-score-val">+{contribution:.1f}</span>
              </summary>
              <div class="geo-score-explain">{detail_text}</div>
            </details>
            """
        )
    st.markdown(_one_line("".join(rows_html)), unsafe_allow_html=True)


# Thresholds are the IR's own (section 2.3.3): >=0.7 is a strong semantic
# match, <0.4 is a high-priority content gap.
def _semantic_alignment_label(similarity: float) -> tuple[str, str]:
    if similarity >= 0.7:
        return "Strong match", "#3FCB86"
    if similarity >= 0.4:
        return "Moderate match", "#EFBB4E"
    return "Weak match — content gap", "#F0605A"


def _render_per_query_analysis(report: dict) -> None:
    features = report.get("features") or {}
    per_query_best_match = features.get("per_query_best_match") or {}
    stability_results = report.get("stability_results") or []

    if not per_query_best_match and not stability_results:
        return

    st.subheader("Per-Query Analysis")
    st.caption(
        "How well your content matches each customer query semantically, and how "
        "consistently AI assistants actually mentioned you when asked that question."
    )

    stability_by_query = {r["query"]: r for r in stability_results}
    queries = list(per_query_best_match.keys()) or [r["query"] for r in stability_results]

    for query in queries:
        match = per_query_best_match.get(query)
        stability = stability_by_query.get(query)

        with st.container(border=True):
            st.markdown('<div class="geo-card-marker"></div>', unsafe_allow_html=True)
            st.markdown(f'**"{query}"**')
            col1, col2 = st.columns([1, 2])
            with col1:
                if stability is not None:
                    st.metric(
                        "AI Mentioned You",
                        f"{stability['mention_count']} / {stability['sample_count']} samples",
                    )
                if match is not None:
                    similarity = match.get("similarity", 0.0)
                    label, color = _semantic_alignment_label(similarity)
                    st.markdown(
                        f'<span style="color:{color}; font-weight:600;">{html.escape(label)}</span>'
                        f' ({similarity:.0%} semantic alignment)',
                        unsafe_allow_html=True,
                    )
            with col2:
                if match is not None and match.get("sentence"):
                    st.caption("Most relevant sentence found on your site for this query:")
                    st.write(f"“{match['sentence']}”")
                else:
                    st.caption("No closely matching sentence was found on your site for this query.")


def _render_recommendations(report: dict) -> None:
    st.subheader("Recommendations")
    st.caption("Ranked by estimated GEO score impact — start from the top.")
    recommendations = report.get("recommendations") or []
    if not recommendations:
        st.write(
            "No recommendations were generated for this run. This can happen if the "
            "AI service was temporarily unavailable — try running the analysis again."
        )
        return

    cards_html = []
    for i, rec in enumerate(recommendations, start=1):
        uplift = rec.get("estimated_uplift") or 0.0
        action = html.escape(rec.get("action", ""))
        cards_html.append(
            f"""
            <div class="geo-rec-card geo-fade-in">
              <div class="geo-rec-rank">{i}</div>
              <div class="geo-rec-text">{action}</div>
              <div class="geo-rec-impact">+{uplift:.1f} pts</div>
            </div>
            """
        )
    st.markdown(_one_line("".join(cards_html)), unsafe_allow_html=True)


def _comparison_hint(target_value: float, competitor_value: float, competitor_name: str, fmt) -> str:
    """Plain-language delta shown on hover (see .geo-hint in app/theme.py) —
    the bars already show both raw numbers, so the hover adds the one thing
    they don't: which way the gap runs and by how much."""
    diff = target_value - competitor_value
    if abs(diff) < 1e-9:
        return f"Same as {competitor_name}"
    direction = "more" if diff > 0 else "less"
    return f"{fmt(abs(diff))} {direction} than {competitor_name}"


def _comparison_bar_row(label: str, target_value, competitor_value, target_name: str, competitor_name: str, fmt) -> str:
    if target_value is None or competitor_value is None:
        return (
            f'<div class="geo-compare-row"><div class="geo-compare-label">'
            f"<span>{html.escape(label)}</span><span>Data not available</span></div></div>"
        )

    max_value = max(target_value, competitor_value, 1e-9)
    target_pct = max(target_value / max_value * 100, 3)
    competitor_pct = max(competitor_value / max_value * 100, 3)
    target_hint = html.escape(_comparison_hint(target_value, competitor_value, competitor_name, fmt))
    competitor_hint = html.escape(_comparison_hint(competitor_value, target_value, target_name, fmt))

    return f"""
    <div class="geo-compare-row">
      <div class="geo-compare-label"><span>{html.escape(label)}</span></div>
      <div class="geo-compare-track geo-hint" data-hint="{target_hint}">
        <span style="width:5.5rem; font-size:0.78rem; color:var(--geo-ink);">{html.escape(target_name)}</span>
        <div class="geo-compare-bar-bg"><div class="geo-compare-bar-fill" style="width:{target_pct:.0f}%; background:linear-gradient(90deg, #FF6E5C, #B457E8 55%, #4F6BF0);"></div></div>
        <span style="font-size:0.78rem; color:var(--geo-text-muted); width:3.2rem; text-align:right;">{fmt(target_value)}</span>
      </div>
      <div class="geo-compare-track geo-hint" data-hint="{competitor_hint}">
        <span style="width:5.5rem; font-size:0.78rem; color:var(--geo-ink);">{html.escape(competitor_name)}</span>
        <div class="geo-compare-bar-bg"><div class="geo-compare-bar-fill" style="width:{competitor_pct:.0f}%; background:rgba(255,255,255,0.28);"></div></div>
        <span style="font-size:0.78rem; color:var(--geo-text-muted); width:3.2rem; text-align:right;">{fmt(competitor_value)}</span>
      </div>
    </div>
    """


def _render_head_to_head(competitor_analysis: list[dict], download_key_prefix: str) -> None:
    target_row = next((r for r in competitor_analysis if r.get("is_target")), None)
    others = [r for r in competitor_analysis if not r.get("is_target")]
    if target_row is None or not others:
        return

    st.markdown("**Head-to-Head Comparison**")
    st.caption("Pick a competitor to see exactly where they're winning — or where you already are.")

    options = {row["name"]: row for row in others}
    selected_name = st.selectbox(
        "Compare with", list(options.keys()), key=f"{download_key_prefix}_h2h_select",
        label_visibility="collapsed",
    )
    competitor_row = options[selected_name]

    mentions_line = (
        f"**{html.escape(target_row['name'])}**: {target_row['mentions']} mentions "
        f"&nbsp;vs&nbsp; **{html.escape(competitor_row['name'])}**: {competitor_row['mentions']} mentions"
    )

    rows_html = "".join(
        [
            _comparison_bar_row(
                "Word Count", target_row["word_count"], competitor_row["word_count"],
                target_row["name"], competitor_row["name"], lambda v: f"{v:.0f}",
            ),
            _comparison_bar_row(
                "Keyword Density", target_row["keyword_density"], competitor_row["keyword_density"],
                target_row["name"], competitor_row["name"], lambda v: f"{v:.1%}",
            ),
            _comparison_bar_row(
                "Keyword Coverage", target_row["keyword_coverage"], competitor_row["keyword_coverage"],
                target_row["name"], competitor_row["name"], lambda v: f"{v:.0%}",
            ),
        ]
    )

    with st.container(border=True):
        st.markdown('<div class="geo-card-marker"></div>', unsafe_allow_html=True)
        st.markdown(mentions_line)
        st.markdown(_one_line(f'<div class="geo-fade-in">{rows_html}</div>'), unsafe_allow_html=True)
        st.caption(competitor_row["reason"])


def _render_competitor_analysis(report: dict, download_key_prefix: str) -> None:
    st.subheader("Competitor Mentions & Content Comparison")
    competitor_analysis = report.get("competitor_analysis")
    if not competitor_analysis:
        competitors = report.get("competitors") or []
        if competitors:
            st.write("Competitors analyzed: " + ", ".join(competitors))
        else:
            st.write("No competitor data available for this run.")
        return

    st.caption(
        "How many times each business was mentioned across the simulated AI responses to "
        "your test queries, and how their on-page content compares to yours."
    )
    max_mentions = max((row["mentions"] for row in competitor_analysis), default=0)
    table_rows = [
        {
            "Business": row["name"] + (" (You)" if row.get("is_target") else ""),
            "Mentions": row["mentions"],
            "Word Count": f"{row['word_count']:,.0f}" if row["word_count"] is not None else "—",
            "Keyword Density": (
                f"{row['keyword_density']:.1%}" if row["keyword_density"] is not None else "—"
            ),
            "Keyword Coverage": (
                f"{row['keyword_coverage']:.0%}" if row["keyword_coverage"] is not None else "—"
            ),
            "Why": row["reason"],
        }
        for row in competitor_analysis
    ]
    st.dataframe(
        table_rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Mentions": st.column_config.ProgressColumn(
                "Mentions", min_value=0, max_value=max(max_mentions, 1), format="%d"
            ),
        },
    )
    st.bar_chart({row["name"]: row["mentions"] for row in competitor_analysis})

    st.write("")
    _render_head_to_head(competitor_analysis, download_key_prefix)


def _render_content_suggestions(report: dict) -> None:
    content_suggestions = report.get("content_suggestions") or {}
    rewritten = content_suggestions.get("rewritten_description")
    blog_ideas = content_suggestions.get("blog_post_ideas") or []
    faq_pairs = content_suggestions.get("faq_pairs") or []

    if not (rewritten or blog_ideas or faq_pairs):
        return

    st.subheader("Content Suggestions")
    st.caption("Ready-to-use copy ideas grounded in this run's analysis.")

    tab_labels = []
    if rewritten:
        tab_labels.append("Description Rewrite")
    if blog_ideas:
        tab_labels.append("Blog Post Ideas")
    if faq_pairs:
        tab_labels.append("FAQ Content")

    tabs = st.tabs(tab_labels)
    tab_iter = iter(tabs)

    if rewritten:
        with next(tab_iter):
            st.write(rewritten)

    if blog_ideas:
        with next(tab_iter):
            for idea in blog_ideas:
                st.write(f"- {idea}")

    if faq_pairs:
        with next(tab_iter):
            for pair in faq_pairs:
                question = pair.get("question") if isinstance(pair, dict) else None
                answer = pair.get("answer") if isinstance(pair, dict) else None
                if question:
                    st.markdown(f"**Q:** {question}")
                if answer:
                    st.markdown(f"**A:** {answer}")
                st.write("")


def render_report(report: dict, download_key_prefix: str = "report") -> None:
    """Render a full GEO analysis report. Shared by the GEO Analysis page
    (a freshly computed report) and the History page (a stored report loaded
    from a past run), so both show identical detail."""
    _render_score_header(report)
    st.divider()

    st.subheader("Why This Score")
    st.write(report.get("visibility_explanation") or "No explanation available for this run.")

    if report.get("score_meaning"):
        st.subheader("What This Means For Your Business")
        st.info(report["score_meaning"])

    _render_score_breakdown(report)
    st.divider()
    _render_per_query_analysis(report)
    st.divider()
    _render_recommendations(report)
    st.divider()
    _render_competitor_analysis(report, download_key_prefix)
    st.divider()
    _render_content_suggestions(report)

    st.divider()
    st.caption("Download a shareable copy of this full report, including charts and tables.")
    pdf_bytes = generate_pdf_report(report)
    st.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name=f"{report.get('business_name', 'business')}_geo_report.pdf",
        mime="application/pdf",
        key=f"{download_key_prefix}_pdf_download",
        use_container_width=False,
    )
