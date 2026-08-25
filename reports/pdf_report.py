import re
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def sanitize_llm_text(text: str | None) -> str:
    if not text:
        return ""

    text = text.replace("&", "&amp;")
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"<(?!/?[bi]>)[^>]*>", "", text)

    return text


def generate_pdf_report(report: dict) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph(f"GEO Visibility Report: {report.get('business_name', 'Unknown')}", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Sector: {report.get('sector', '')}", styles["Normal"]))
    story.append(Paragraph(f"Website: {report.get('url', '')}", styles["Normal"]))
    story.append(Spacer(1, 12))

    geo_score = report.get("geo_score", 0.0)
    story.append(Paragraph(f"GEO Score: {geo_score:.1f} / 100", styles["Heading2"]))
    story.append(Spacer(1, 12))

    explanation = sanitize_llm_text(report.get("visibility_explanation"))
    if explanation:
        story.append(Paragraph("Why this score:", styles["Heading3"]))
        story.append(Paragraph(explanation, styles["Normal"]))
        story.append(Spacer(1, 12))

    recommendations = report.get("recommendations") or []
    if recommendations:
        story.append(Paragraph("Recommendations (ranked by estimated impact):", styles["Heading3"]))
        for rec in recommendations:
            action = sanitize_llm_text(rec.get("action", ""))
            uplift = rec.get("estimated_uplift", 0.0)
            story.append(Paragraph(f"&bull; {action} (est. +{uplift:.1f} points)", styles["Normal"]))
        story.append(Spacer(1, 12))

    content_suggestions = report.get("content_suggestions") or {}
    rewritten = sanitize_llm_text(content_suggestions.get("rewritten_description"))
    if rewritten:
        story.append(Paragraph("Suggested description rewrite:", styles["Heading3"]))
        story.append(Paragraph(rewritten, styles["Normal"]))

    doc.build(story)
    return buffer.getvalue()
