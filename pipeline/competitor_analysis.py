# pipeline/competitor_analysis.py
"""Competitor mention counts and a content-based explanation of the gap.

Mention counts come from the stability check (pipeline.stability), which
already samples simulated AI responses per query. The "why" is derived
directly from the same rule-based features already computed for each
competitor (pipeline.assemble) — no extra LLM call, so this never depends on
API quota.
"""

ADVANTAGE_MARGIN = 1.2


def _build_reason(business_features: dict, competitor_detail: dict) -> str:
    reasons = []

    business_word_count = business_features.get("word_count", 0)
    if competitor_detail["word_count"] > business_word_count * ADVANTAGE_MARGIN:
        reasons.append(
            f"more content ({competitor_detail['word_count']:.0f} vs "
            f"{business_word_count:.0f} words)"
        )

    business_density = business_features.get("keyword_density", 0.0)
    if competitor_detail["keyword_density"] > business_density * ADVANTAGE_MARGIN:
        reasons.append("denser keyword usage")

    business_coverage = business_features.get("keyword_coverage", 0.0)
    if competitor_detail["keyword_coverage"] > business_coverage * ADVANTAGE_MARGIN:
        reasons.append(
            f"broader keyword coverage ({competitor_detail['keyword_coverage']:.0%} "
            f"vs {business_coverage:.0%})"
        )

    if not reasons:
        return (
            "No clear content advantage over your site was found — the gap may "
            "come from brand recognition or factors outside on-page content."
        )
    return "Likely explained by " + ", ".join(reasons) + "."


def build_competitor_analysis(
    competitors: list[dict],
    competitor_details: list[dict],
    mention_totals: dict,
    business_features: dict,
    business_name: str,
    business_mention_total: int,
) -> list[dict]:
    """One row per business (target first, then competitors), sorted by
    mention count descending, for the GEO Analysis page's comparison table."""
    details_by_name = {d["name"]: d for d in competitor_details}

    rows = [
        {
            "name": business_name,
            "mentions": business_mention_total,
            "word_count": business_features.get("word_count"),
            "keyword_density": business_features.get("keyword_density"),
            "keyword_coverage": business_features.get("keyword_coverage"),
            "reason": "This is your business.",
            "is_target": True,
        }
    ]

    for competitor in competitors:
        name = competitor["name"]
        detail = details_by_name.get(name)
        mentions = mention_totals.get(name, 0)
        if detail is None:
            rows.append(
                {
                    "name": name,
                    "mentions": mentions,
                    "word_count": None,
                    "keyword_density": None,
                    "keyword_coverage": None,
                    "reason": "Competitor site could not be scraped for a content comparison.",
                    "is_target": False,
                }
            )
            continue
        rows.append(
            {
                "name": name,
                "mentions": mentions,
                "word_count": detail["word_count"],
                "keyword_density": detail["keyword_density"],
                "keyword_coverage": detail["keyword_coverage"],
                "reason": _build_reason(business_features, detail),
                "is_target": False,
            }
        )

    target_row = rows[0]
    other_rows = sorted(rows[1:], key=lambda r: r["mentions"], reverse=True)
    return [target_row] + other_rows
