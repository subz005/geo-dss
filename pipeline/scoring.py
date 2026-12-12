# pipeline/scoring.py
"""Weighted composite GEO score, per Investigation Report section 2.3.3.

The score is a transparent weighted sum of five sub-components, each
normalized to [0, 1]:

    Content Volume     20%   sigmoid centered at 800 words
    Keyword Coverage    20%   raw coverage ratio + TF-IDF per-keyword relevance
    Keyword Density    15%   piecewise-linear peak at 2.5%, exponential penalty past 5%
    Content Structure  15%   sentence length, paragraphs, Flesch-Kincaid, zero-shot signals
    Competitive Edge   30%   TF-IDF similarity, semantic alignment, competitor ratios

Because every weight is a known constant and every input is either a rule-
based text statistic or the output of a pretrained ML model (TF-IDF fit
per-business, zero-shot NLI classification, sentence-transformer semantic
similarity — see pipeline.assemble), the score decomposition is itself
arithmetic and needs no post-hoc interpretability method: see
pipeline.explainability.explain_score.

Provenance of these specific numbers, checked directly against the source
rather than assumed (see ml/train_model.py for the empirical alternative —
a model trained on this project's own labeled outcome data, reported as a
validation comparison against the weights below rather than a replacement
for them):

- The five-way WEIGHTS split (20/20/15/15/30) is an engineering prior, not
  drawn from an external source. ml/train_model.py's weight_comparison
  output is this project's own empirical check on it.
- Penalizing keyword stuffing (KEYWORD_DENSITY_STUFFING) is qualitatively
  supported by Aggarwal et al. (2023) — "GEO: Generative Engine
  Optimization," arXiv:2311.09735 — whose Table 1 shows Keyword Stuffing
  scoring *below* their no-optimization baseline (17.8 vs 19.5). That paper
  does not, however, propose the specific 2.5%/5% thresholds used here, or
  any of this module's other weights/thresholds — those are this project's
  own defaults. The same paper's top-performing methods are Cite Sources
  and Statistics Addition, which is why statistical_evidence and
  authority_citation (see pipeline.zeroshot) are scored at all — that part
  of the citation is accurate.
- IDEAL_READABILITY_GRADE (8th-grade Flesch-Kincaid) reflects the
  readability/health-literacy consensus target for general-audience web
  content, traceable to the metric's origin (Flesch, 1948; Kincaid et al.,
  1975) rather than to Aggarwal et al.
- CONTENT_VOLUME_CENTER (800 words) and IDEAL_SENTENCE_LENGTH /
  IDEAL_PARAGRAPH_COUNT have no peer-reviewed backing found for these exact
  figures; a large-scale analysis of AI Overview citations (Ahrefs, 2026)
  found ~zero correlation between source word count and citation position,
  suggesting content volume may be a weaker generative-engine signal than
  in traditional SEO. Documented here as a known limitation rather than an
  established finding.
"""
import math

WEIGHTS = {
    "content_volume": 20,
    "keyword_coverage": 20,
    "keyword_density": 15,
    "content_structure": 15,
    "competitive_edge": 30,
}

CATEGORY_THRESHOLDS = (
    (80, "Excellent"),
    (65, "Good"),
    (50, "Average"),
    (35, "Below Average"),
)

CONTENT_VOLUME_CENTER = 800.0
CONTENT_VOLUME_STEEPNESS = 0.004

KEYWORD_DENSITY_PEAK = 0.025
KEYWORD_DENSITY_STUFFING = 0.05

IDEAL_SENTENCE_LENGTH = 18.0
IDEAL_PARAGRAPH_COUNT = 8.0
IDEAL_READABILITY_GRADE = 8.0


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _triangular(value: float, peak: float, width: float) -> float:
    """Score in [0, 1] that peaks at `peak` and falls off linearly to 0 at +/- width."""
    if width <= 0:
        return 1.0 if value == peak else 0.0
    return _clamp(1.0 - abs(value - peak) / width)


def content_volume_score(word_count: float) -> float:
    exponent = -CONTENT_VOLUME_STEEPNESS * (word_count - CONTENT_VOLUME_CENTER)
    return 1.0 / (1.0 + math.exp(exponent))


def keyword_coverage_score(keyword_coverage: float, keyword_relevance: dict) -> float:
    relevance_values = list(keyword_relevance.values())
    avg_relevance = sum(relevance_values) / len(relevance_values) if relevance_values else 0.0
    return _clamp(0.5 * keyword_coverage + 0.5 * avg_relevance)


def keyword_density_score(keyword_density: float) -> float:
    if keyword_density <= KEYWORD_DENSITY_PEAK:
        return _clamp(keyword_density / KEYWORD_DENSITY_PEAK)
    if keyword_density <= KEYWORD_DENSITY_STUFFING:
        span = KEYWORD_DENSITY_STUFFING - KEYWORD_DENSITY_PEAK
        decay = (keyword_density - KEYWORD_DENSITY_PEAK) / span
        return _clamp(1.0 - 0.5 * decay)
    overshoot = keyword_density - KEYWORD_DENSITY_STUFFING
    return _clamp(0.5 * math.exp(-40 * overshoot))


def content_structure_score(
    avg_sentence_length: float,
    paragraph_count: float,
    flesch_kincaid_grade: float,
    statistical_evidence: float,
    authority_citation: float,
    faq_content: float,
) -> float:
    sentence_length_component = _triangular(avg_sentence_length, IDEAL_SENTENCE_LENGTH, 18.0)
    paragraph_component = _clamp(paragraph_count / IDEAL_PARAGRAPH_COUNT)
    readability_component = _triangular(flesch_kincaid_grade, IDEAL_READABILITY_GRADE, 8.0)
    structure_component = (sentence_length_component + paragraph_component + readability_component) / 3.0

    zeroshot_component = (statistical_evidence + authority_citation + faq_content) / 3.0

    return _clamp(0.5 * structure_component + 0.5 * zeroshot_component)


def competitive_edge_score(
    topical_fit_score: float,
    query_content_alignment: float,
    competitor_word_count_ratio: float,
    competitor_keyword_density_ratio: float,
) -> float:
    return _clamp(
        (
            topical_fit_score
            + query_content_alignment
            + competitor_word_count_ratio
            + competitor_keyword_density_ratio
        )
        / 4.0
    )


def score_components(features: dict) -> dict:
    """Compute all five [0, 1] sub-component scores from a feature dict."""
    return {
        "content_volume": content_volume_score(features["word_count"]),
        "keyword_coverage": keyword_coverage_score(
            features["keyword_coverage"], features.get("keyword_relevance", {})
        ),
        "keyword_density": keyword_density_score(features["keyword_density"]),
        "content_structure": content_structure_score(
            features["avg_sentence_length"],
            features["paragraph_count"],
            features["flesch_kincaid_grade"],
            features["statistical_evidence"],
            features["authority_citation"],
            features["faq_content"],
        ),
        "competitive_edge": competitive_edge_score(
            features["topical_fit_score"],
            features["query_content_alignment"],
            features.get("competitor_word_count_ratio", 0.5),
            features.get("competitor_keyword_density_ratio", 0.5),
        ),
    }


def compute_geo_score(features: dict) -> float:
    """The GEO Score: a weighted sum of the five sub-components, on a 0-100 scale."""
    components = score_components(features)
    return sum(components[name] * WEIGHTS[name] for name in WEIGHTS)


def score_category(geo_score: float) -> str:
    for threshold, label in CATEGORY_THRESHOLDS:
        if geo_score >= threshold:
            return label
    return "Poor"


def ai_visibility_estimate(features: dict) -> float:
    """Auxiliary 0-10 visibility estimate combining content volume, keyword
    relevance, and semantic alignment — the three ML-derived signals most
    predictive of whether AI assistants surface the business at all."""
    relevance_values = list(features.get("keyword_relevance", {}).values())
    avg_relevance = sum(relevance_values) / len(relevance_values) if relevance_values else 0.0

    volume = content_volume_score(features["word_count"])
    alignment = features["query_content_alignment"]

    return _clamp(0.3 * volume + 0.35 * avg_relevance + 0.35 * alignment) * 10
