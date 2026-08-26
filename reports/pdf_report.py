import re
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def sanitize_llm_text(text: str | None) -> str:
    if not text:
        return ""

    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)

    return text


def _plain_escape(text: str | None) -> str:
    if not text:
        return ""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _safe_paragraph(raw_text: str | None, style):
    sanitized = sanitize_llm_text(raw_text)
    try:
        return Paragraph(sanitized, style)
    except Exception:
        return Paragraph(_plain_escape(raw_text), style)


def generate_pdf_report(report: dict) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    business_name_escaped = _plain_escape(report.get("business_name") or "Unknown")
    sector_escaped = _plain_escape(report.get("sector") or "")
    url_escaped = _plain_escape(report.get("url") or "")

    story.append(Paragraph(f"GEO Visibility Report: {business_name_escaped}", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Sector: {sector_escaped}", styles["Normal"]))
    story.append(Paragraph(f"Website: {url_escaped}", styles["Normal"]))
    story.append(Spacer(1, 12))

    geo_score = report.get("geo_score") or 0.0
    story.append(Paragraph(f"GEO Score: {geo_score:.1f} / 100", styles["Heading2"]))
    story.append(Spacer(1, 12))

    visibility_explanation = report.get("visibility_explanation")
    if visibility_explanation:
        story.append(Paragraph("Why this score:", styles["Heading3"]))
        story.append(_safe_paragraph(visibility_explanation, styles["Normal"]))
        story.append(Spacer(1, 12))

    recommendations = report.get("recommendations") or []
    if recommendations:
        story.append(Paragraph("Recommendations (ranked by estimated impact):", styles["Heading3"]))
        for rec in recommendations:
            uplift = rec.get("estimated_uplift") or 0.0
            action_raw = rec.get("action", "")
            action_sanitized = sanitize_llm_text(action_raw)
            line = f"&bull; {action_sanitized} (est. +{uplift:.1f} points)"
            try:
                story.append(Paragraph(line, styles["Normal"]))
            except Exception:
                fallback_line = f"&bull; {_plain_escape(action_raw)} (est. +{uplift:.1f} points)"
                story.append(Paragraph(fallback_line, styles["Normal"]))
        story.append(Spacer(1, 12))

    content_suggestions = report.get("content_suggestions") or {}
    rewritten_raw = content_suggestions.get("rewritten_description")
    if rewritten_raw:
        story.append(Paragraph("Suggested description rewrite:", styles["Heading3"]))
        story.append(_safe_paragraph(rewritten_raw, styles["Normal"]))

    doc.build(story)
    return buffer.getvalue()
