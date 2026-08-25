def build_feature_summary(features: dict) -> str:
    return (
        f"Content volume: {features['word_count']} words across "
        f"{features['paragraph_count']} paragraphs (avg sentence length "
        f"{features['avg_sentence_length']:.1f} words, Flesch-Kincaid grade "
        f"{features['flesch_kincaid_grade']:.1f}). "
        f"Keyword coverage: {features['keyword_coverage']:.0%} of target keywords "
        f"present, keyword density {features['keyword_density']:.1%}. "
        f"Competitive topical fit: {features['topical_fit_score']:.2f} (0-1 scale, "
        f"relative to competitor content). "
        f"Content structure signals: statistical evidence "
        f"{features['statistical_evidence']:.2f}, authority citations "
        f"{features['authority_citation']:.2f}, FAQ structure "
        f"{features['faq_content']:.2f} (all 0-1 confidence scores). "
        f"Query-content semantic alignment: {features['query_content_alignment']:.2f} "
        f"(0-1 scale)."
    )
