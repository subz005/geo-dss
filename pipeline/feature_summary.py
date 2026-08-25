SUMMARY_FEATURE_NAMES = (
    "word_count",
    "paragraph_count",
    "avg_sentence_length",
    "flesch_kincaid_grade",
    "keyword_coverage",
    "keyword_density",
    "topical_fit_score",
    "statistical_evidence",
    "authority_citation",
    "faq_content",
    "query_content_alignment",
)


def build_feature_summary(features: dict) -> str:
    return (
        f"Content volume — word_count: {features['word_count']} words, "
        f"paragraph_count: {features['paragraph_count']} paragraphs, "
        f"avg_sentence_length: {features['avg_sentence_length']:.1f} words, "
        f"flesch_kincaid_grade: {features['flesch_kincaid_grade']:.1f}. "
        f"Keywords — keyword_coverage: {features['keyword_coverage']:.0%}, "
        f"keyword_density: {features['keyword_density']:.1%}. "
        f"Competitive fit — topical_fit_score: {features['topical_fit_score']:.2f} "
        f"(0-1 scale, relative to competitor content). "
        f"Content structure — statistical_evidence: {features['statistical_evidence']:.2f}, "
        f"authority_citation: {features['authority_citation']:.2f}, "
        f"faq_content: {features['faq_content']:.2f} (all 0-1 confidence scores). "
        f"Query alignment — query_content_alignment: "
        f"{features['query_content_alignment']:.2f} (0-1 scale)."
    )
