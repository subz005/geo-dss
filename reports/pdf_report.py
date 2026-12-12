import re
from datetime import datetime, timezone
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing

# --- Brand palette -------------------------------------------------------
# Mirrors app/theme.py's --geo-ink / --geo-accent / --geo-light-band so a
# downloaded PDF reads as the same product as the live dashboard.
PRIMARY = colors.HexColor("#1B1A23")
ACCENT = colors.HexColor("#4F3DE8")
LIGHT_BAND = colors.HexColor("#F6F5FA")
BORDER_GRAY = colors.HexColor("#E7E5F0")
TEXT_GRAY = colors.HexColor("#3B3B3B")
MUTED_GRAY = colors.HexColor("#6E6C7C")
TARGET_HIGHLIGHT = colors.HexColor("#EDEAFB")

CATEGORY_COLORS = {
    "Excellent": colors.HexColor("#1E8E5A"),
    "Good": colors.HexColor("#2E86AB"),
    "Average": colors.HexColor("#C98A1F"),
    "Below Average": colors.HexColor("#D9642C"),
    "Poor": colors.HexColor("#C0392B"),
}

PAGE_MARGIN = 1.6 * cm
CONTENT_WIDTH = A4[0] - 2 * PAGE_MARGIN


def sanitize_llm_text(text: str | None) -> str:
    if not text:
        return ""

    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)

    return text


def _plain_escape(text) -> str:
    if not text:
        return ""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _get_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportTitle", parent=styles["Title"], textColor=PRIMARY, fontSize=20, leading=24,
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportSubtitle", parent=styles["Normal"], textColor=MUTED_GRAY, fontSize=10,
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionHeading", parent=styles["Heading2"], textColor=PRIMARY, fontSize=13,
            spaceBefore=14, spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "BodyGray", parent=styles["Normal"], textColor=TEXT_GRAY, fontSize=10, leading=14,
        )
    )
    styles.add(
        ParagraphStyle(
            "Caption", parent=styles["Normal"], textColor=MUTED_GRAY, fontSize=8.5, leading=11,
        )
    )
    styles.add(
        ParagraphStyle(
            "ScoreBig", parent=styles["Normal"], fontSize=34, leading=38, fontName="Helvetica-Bold",
        )
    )
    styles.add(
        ParagraphStyle(
            "CategoryChip", parent=styles["Normal"], fontSize=11, fontName="Helvetica-Bold",
            alignment=TA_CENTER,
        )
    )
    styles.add(ParagraphStyle("CellText", parent=styles["Normal"], fontSize=8.5, leading=11))
    styles.add(
        ParagraphStyle(
            "CellTextBold", parent=styles["CellText"], fontName="Helvetica-Bold",
        )
    )
    return styles


def _safe_paragraph(raw_text: str | None, style):
    sanitized = sanitize_llm_text(raw_text)
    try:
        return Paragraph(sanitized, style)
    except Exception:
        return Paragraph(_plain_escape(raw_text), style)


def _safe_labeled_paragraph(label: str, raw_text: str | None, style):
    """Like _safe_paragraph, but prepends a bold label (e.g. "Q:") that is
    itself real markup, not escaped along with the LLM-sourced text after it."""
    sanitized = sanitize_llm_text(raw_text)
    try:
        return Paragraph(f"<b>{label}</b> {sanitized}", style)
    except Exception:
        return Paragraph(f"{label} {_plain_escape(raw_text)}", style)


def _section_heading(title: str, styles, caption: str | None = None) -> list:
    """Heading (+ optional caption) for one report section, as a list meant
    to be the start of a KeepTogether group alongside that section's table
    or body text — a heading is otherwise just another flowable, so on its
    own it can print at the very bottom of a page while everything under it
    gets pushed to the next, leaving the reader a page break with nothing
    on either side of it."""
    block = [Paragraph(title, styles["SectionHeading"])]
    if caption:
        block.append(Paragraph(caption, styles["Caption"]))
    return block


def _section_divider() -> list:
    return [Spacer(1, 4), HRFlowable(width=CONTENT_WIDTH, thickness=0.5, color=BORDER_GRAY), Spacer(1, 10)]


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BORDER_GRAY)
    canvas.setLineWidth(0.5)
    canvas.line(PAGE_MARGIN, 1.2 * cm, A4[0] - PAGE_MARGIN, 1.2 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED_GRAY)
    canvas.drawString(PAGE_MARGIN, 0.8 * cm, "GEO Visibility Report")
    canvas.drawRightString(A4[0] - PAGE_MARGIN, 0.8 * cm, f"Page {canvas.getPageNumber()}")
    canvas.restoreState()


def _truncate_label(label: str, max_len: int = 16) -> str:
    label = str(label)
    return label if len(label) <= max_len else label[: max_len - 1] + "…"


def _build_bar_chart(
    labels: list[str], values: list[float], bar_color=ACCENT, highlight_index: int | None = None,
    value_format: str = "%0.1f", height: float = 4.6 * cm,
) -> Drawing | None:
    """A vector bar chart embedded directly in the PDF page (not a raster
    image) built from the same (label, value) pairs shown in the equivalent
    st.bar_chart on the GEO Analysis page. Returns None on any failure or
    empty input so a charting edge case never breaks PDF generation."""
    if not labels or not values or len(labels) != len(values):
        return None

    try:
        drawing_height = height
        drawing = Drawing(CONTENT_WIDTH, drawing_height)

        chart = VerticalBarChart()
        chart.x = 45
        chart.y = 45
        chart.width = CONTENT_WIDTH - 60
        chart.height = drawing_height - 60
        chart.data = [values]

        max_value = max(values) if values else 1.0
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueMax = max(max_value * 1.25, 1.0)
        chart.valueAxis.labels.fontSize = 7
        chart.valueAxis.labels.fillColor = MUTED_GRAY

        chart.categoryAxis.categoryNames = [_truncate_label(label) for label in labels]
        chart.categoryAxis.labels.fontSize = 7
        chart.categoryAxis.labels.fillColor = TEXT_GRAY
        chart.categoryAxis.labels.angle = 25
        chart.categoryAxis.labels.dy = -8
        chart.categoryAxis.labels.dx = -2

        chart.barLabelFormat = value_format
        chart.barLabels.fontSize = 7
        chart.barLabels.fillColor = TEXT_GRAY
        chart.barLabels.nudge = 6

        chart.bars[0].fillColor = bar_color
        chart.bars[0].strokeColor = None
        if highlight_index is not None and 0 <= highlight_index < len(values):
            try:
                chart.bars[(0, highlight_index)].fillColor = PRIMARY
            except Exception:
                pass

        chart.strokeColor = None
        chart.valueAxis.strokeColor = BORDER_GRAY
        chart.categoryAxis.strokeColor = BORDER_GRAY

        drawing.add(chart)
        return drawing
    except Exception:
        return None


def _score_summary_table(report: dict, styles) -> Table:
    geo_score = report.get("geo_score")
    category = report.get("category")
    visibility_estimate = report.get("ai_visibility_estimate")

    score_text = f"{geo_score:.1f}" if geo_score is not None else "N/A"
    score_color = CATEGORY_COLORS.get(category, PRIMARY)

    score_cell = [
        Paragraph(score_text, ParagraphStyle("ScoreVal", parent=styles["ScoreBig"], textColor=score_color)),
        Paragraph("GEO SCORE / 100", styles["Caption"]),
    ]
    if category:
        score_cell.append(
            Paragraph(category.upper(), ParagraphStyle("CatVal", parent=styles["CategoryChip"], textColor=score_color))
        )

    visibility_text = f"{visibility_estimate:.1f} / 10" if visibility_estimate is not None else "N/A"
    visibility_cell = [
        Paragraph(visibility_text, ParagraphStyle("VisVal", parent=styles["ScoreBig"], fontSize=22, leading=26, textColor=PRIMARY)),
        Paragraph("AI VISIBILITY ESTIMATE", styles["Caption"]),
    ]

    table = Table(
        [[score_cell, visibility_cell]],
        colWidths=[CONTENT_WIDTH * 0.5, CONTENT_WIDTH * 0.5],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BAND),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
                ("LINEAFTER", (0, 0), (0, 0), 0.75, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 14),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    return table


def _score_breakdown_table(explanation_rows: list[dict], styles) -> Table:
    header = ["Component", "Score", "Weight", "Points Contributed"]
    data = [header]
    for row in explanation_rows:
        component_score = row.get("component_score")
        weight = row.get("weight")
        contribution = row.get("contribution", 0.0)
        data.append(
            [
                _plain_escape(row.get("label", row.get("feature", ""))),
                f"{component_score:.0%}" if component_score is not None else "—",
                f"{weight:.0f}%" if weight is not None else "—",
                f"+{contribution:.1f} pts",
            ]
        )

    table = Table(
        data,
        colWidths=[CONTENT_WIDTH * 0.34, CONTENT_WIDTH * 0.2, CONTENT_WIDTH * 0.2, CONTENT_WIDTH * 0.26],
        repeatRows=1,
    )
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), LIGHT_BAND))
    table.setStyle(TableStyle(style))
    return table


def _competitor_table(competitor_analysis: list[dict], styles) -> Table:
    header = ["Business", "Mentions", "Word Count", "Density", "Coverage", "Why This Business"]
    data = [header]
    highlight_rows = []
    for i, row in enumerate(competitor_analysis, start=1):
        name = _plain_escape(row.get("name", ""))
        if row.get("is_target"):
            name += " (You)"
            highlight_rows.append(i)
        word_count = row.get("word_count")
        keyword_density = row.get("keyword_density")
        keyword_coverage = row.get("keyword_coverage")
        cell_style = styles["CellTextBold"] if row.get("is_target") else styles["CellText"]
        data.append(
            [
                Paragraph(name, cell_style),
                str(row.get("mentions", 0)),
                f"{word_count:.0f}" if word_count is not None else "—",
                f"{keyword_density:.1%}" if keyword_density is not None else "—",
                f"{keyword_coverage:.0%}" if keyword_coverage is not None else "—",
                Paragraph(_plain_escape(row.get("reason", "")), styles["CellText"]),
            ]
        )

    col_widths = [
        CONTENT_WIDTH * 0.15, CONTENT_WIDTH * 0.1, CONTENT_WIDTH * 0.12,
        CONTENT_WIDTH * 0.1, CONTENT_WIDTH * 0.1, CONTENT_WIDTH * 0.43,
    ]
    table = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("ALIGN", (1, 0), (4, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(data)):
        if i in highlight_rows:
            style.append(("BACKGROUND", (0, i), (-1, i), TARGET_HIGHLIGHT))
        elif i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), LIGHT_BAND))
    table.setStyle(TableStyle(style))
    return table


def _per_query_table(per_query_best_match: dict, stability_by_query: dict, styles) -> Table:
    header = ["Query", "Semantic Alignment", "Most Relevant Sentence on Your Site", "AI Mentioned You"]
    data = [header]
    queries = list(per_query_best_match.keys()) or list(stability_by_query.keys())
    for query in queries:
        match = per_query_best_match.get(query) or {}
        stability = stability_by_query.get(query) or {}
        similarity = match.get("similarity")
        sentence = match.get("sentence")
        sample_count = stability.get("sample_count")
        mention_count = stability.get("mention_count")

        alignment_text = f"{similarity:.0%}" if similarity is not None else "—"
        mention_text = f"{mention_count} / {sample_count}" if sample_count is not None else "—"

        data.append(
            [
                Paragraph(_plain_escape(query), styles["CellText"]),
                alignment_text,
                Paragraph(_plain_escape(sentence) if sentence else "—", styles["CellText"]),
                mention_text,
            ]
        )

    col_widths = [
        CONTENT_WIDTH * 0.17, CONTENT_WIDTH * 0.19, CONTENT_WIDTH * 0.46, CONTENT_WIDTH * 0.18,
    ]
    table = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("ALIGN", (3, 0), (3, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), LIGHT_BAND))
    table.setStyle(TableStyle(style))
    return table


def generate_pdf_report(report: dict) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=PAGE_MARGIN, rightMargin=PAGE_MARGIN,
        topMargin=PAGE_MARGIN, bottomMargin=PAGE_MARGIN,
    )
    styles = _get_styles()
    story = []

    business_name_escaped = _plain_escape(report.get("business_name") or "Unknown")
    sector_escaped = _plain_escape(report.get("sector") or "")
    url_escaped = _plain_escape(report.get("url") or "")
    generated_on = datetime.now(timezone.utc).strftime("%d %B %Y")

    # --- Header -----------------------------------------------------
    story.append(Paragraph(f"GEO Visibility Report: {business_name_escaped}", styles["ReportTitle"]))
    subtitle_parts = [p for p in [sector_escaped, url_escaped] if p]
    if subtitle_parts:
        story.append(Paragraph(" &nbsp;|&nbsp; ".join(subtitle_parts), styles["ReportSubtitle"]))
    story.append(Paragraph(f"Generated {generated_on}", styles["Caption"]))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width=CONTENT_WIDTH, thickness=1, color=BORDER_GRAY))
    story.append(Spacer(1, 12))

    # --- Executive summary -------------------------------------------
    story.append(_score_summary_table(report, styles))
    story.append(Spacer(1, 14))

    visibility_explanation = report.get("visibility_explanation")
    if visibility_explanation:
        story.append(
            KeepTogether(
                [
                    *_section_heading("Why This Score", styles),
                    _safe_paragraph(visibility_explanation, styles["BodyGray"]),
                ]
            )
        )

    score_meaning = report.get("score_meaning")
    if score_meaning:
        story.extend(_section_divider())
        story.append(
            KeepTogether(
                [
                    *_section_heading("What This Means For Your Business", styles),
                    _safe_paragraph(score_meaning, styles["BodyGray"]),
                ]
            )
        )

    # --- Score breakdown: table + chart -------------------------------
    explanation_rows = report.get("explanation") or []
    if explanation_rows:
        story.extend(_section_divider())
        story.append(
            KeepTogether(
                [
                    *_section_heading(
                        "Score Breakdown",
                        styles,
                        caption="Each component's share of the GEO Score. All five values sum exactly to the score above.",
                    ),
                    Spacer(1, 8),
                    _score_breakdown_table(explanation_rows, styles),
                ]
            )
        )
        chart = _build_bar_chart(
            labels=[row.get("label", row.get("feature", "")) for row in explanation_rows],
            values=[row.get("contribution", 0.0) for row in explanation_rows],
            bar_color=ACCENT,
        )
        if chart is not None:
            story.append(Spacer(1, 10))
            story.append(chart)

    # --- Per-query analysis: semantic alignment + AI mention consistency ----
    features = report.get("features") or {}
    per_query_best_match = features.get("per_query_best_match") or {}
    stability_results = report.get("stability_results") or []
    stability_by_query = {r.get("query"): r for r in stability_results}
    if per_query_best_match or stability_results:
        story.extend(_section_divider())
        story.append(
            KeepTogether(
                [
                    *_section_heading(
                        "Per-Query Analysis",
                        styles,
                        caption="How well your content matches each customer query semantically, and how "
                        "consistently AI assistants mentioned you when asked.",
                    ),
                    Spacer(1, 8),
                    _per_query_table(per_query_best_match, stability_by_query, styles),
                ]
            )
        )

    # --- Recommendations ----------------------------------------------
    recommendations = report.get("recommendations") or []
    if recommendations:
        story.extend(_section_divider())
        rec_lines = []
        for i, rec in enumerate(recommendations, start=1):
            uplift = rec.get("estimated_uplift") or 0.0
            action_sanitized = sanitize_llm_text(rec.get("action", ""))
            line = f"<b>{i}.</b> {action_sanitized} &nbsp;<font color='#4F3DE8'>(est. +{uplift:.1f} pts)</font>"
            try:
                rec_lines.append(Paragraph(line, styles["BodyGray"]))
            except Exception:
                fallback_line = f"{i}. {_plain_escape(rec.get('action', ''))} (est. +{uplift:.1f} pts)"
                rec_lines.append(Paragraph(fallback_line, styles["BodyGray"]))
            rec_lines.append(Spacer(1, 5))
        heading = _section_heading("Recommendations (Ranked by Estimated Impact)", styles)
        # Only the heading and the first recommendation are pinned together —
        # pinning the whole (variable-length) list could push it past a full
        # page and force an ugly all-or-nothing jump; the rest flows normally.
        story.append(KeepTogether([*heading, *rec_lines[:2]]))
        story.extend(rec_lines[2:])

    # --- Competitor analysis: table + chart ---------------------------
    competitor_analysis = report.get("competitor_analysis") or []
    if competitor_analysis:
        story.extend(_section_divider())
        story.append(
            KeepTogether(
                [
                    *_section_heading(
                        "Competitor Mentions &amp; Content Comparison",
                        styles,
                        caption="How often each business was mentioned across simulated AI responses to your "
                        "test queries, and how their on-page content compares to yours.",
                    ),
                    Spacer(1, 8),
                    _competitor_table(competitor_analysis, styles),
                ]
            )
        )
        target_index = next(
            (i for i, row in enumerate(competitor_analysis) if row.get("is_target")), None
        )
        chart = _build_bar_chart(
            labels=[row.get("name", "") for row in competitor_analysis],
            values=[row.get("mentions", 0) for row in competitor_analysis],
            bar_color=ACCENT,
            highlight_index=target_index,
            value_format="%0.0f",
        )
        if chart is not None:
            story.append(Spacer(1, 10))
            story.append(chart)
    elif report.get("competitors"):
        story.extend(_section_divider())
        story.append(
            KeepTogether(
                [
                    *_section_heading("Competitors Analyzed", styles),
                    Paragraph(_plain_escape(", ".join(report["competitors"])), styles["BodyGray"]),
                ]
            )
        )

    # --- Content suggestions -------------------------------------------
    content_suggestions = report.get("content_suggestions") or {}
    rewritten_raw = content_suggestions.get("rewritten_description")
    blog_ideas = content_suggestions.get("blog_post_ideas") or []
    faq_pairs = content_suggestions.get("faq_pairs") or []
    if rewritten_raw or blog_ideas or faq_pairs:
        story.extend(_section_divider())
        heading = _section_heading("Content Suggestions", styles)
        if rewritten_raw:
            story.append(
                KeepTogether(
                    [
                        *heading,
                        Paragraph("Suggested description rewrite:", styles["BodyGray"]),
                        _safe_paragraph(rewritten_raw, styles["BodyGray"]),
                    ]
                )
            )
            heading = []
            story.append(Spacer(1, 8))
        if blog_ideas:
            idea_paragraphs = [_safe_paragraph(f"• {idea}", styles["BodyGray"]) for idea in blog_ideas]
            story.append(
                KeepTogether(
                    [*heading, Paragraph("Blog post ideas:", styles["BodyGray"]), *idea_paragraphs[:2]]
                )
            )
            story.extend(idea_paragraphs[2:])
            heading = []
            story.append(Spacer(1, 8))
        if faq_pairs:
            faq_lines = []
            for pair in faq_pairs:
                question = pair.get("question") if isinstance(pair, dict) else None
                answer = pair.get("answer") if isinstance(pair, dict) else None
                if question:
                    faq_lines.append(_safe_labeled_paragraph("Q:", question, styles["BodyGray"]))
                if answer:
                    faq_lines.append(_safe_labeled_paragraph("A:", answer, styles["BodyGray"]))
                faq_lines.append(Spacer(1, 6))
            story.append(
                KeepTogether([*heading, Paragraph("Suggested FAQ content:", styles["BodyGray"]), *faq_lines[:2]])
            )
            story.extend(faq_lines[2:])

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
