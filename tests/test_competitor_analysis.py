from pipeline.competitor_analysis import build_competitor_analysis


def _business_features(**overrides) -> dict:
    features = {"word_count": 400.0, "keyword_density": 0.02, "keyword_coverage": 0.4}
    features.update(overrides)
    return features


def test_target_business_is_always_the_first_row():
    rows = build_competitor_analysis(
        competitors=[{"name": "Rival", "url": "https://rival.test"}],
        competitor_details=[{"name": "Rival", "word_count": 100, "keyword_density": 0.01, "keyword_coverage": 0.1}],
        mention_totals={"Rival": 5},
        business_features=_business_features(),
        business_name="Acme",
        business_mention_total=2,
    )

    assert rows[0]["name"] == "Acme"
    assert rows[0]["is_target"] is True
    assert rows[0]["mentions"] == 2


def test_competitor_rows_sorted_by_mentions_descending():
    rows = build_competitor_analysis(
        competitors=[{"name": "A"}, {"name": "B"}],
        competitor_details=[
            {"name": "A", "word_count": 100, "keyword_density": 0.01, "keyword_coverage": 0.1},
            {"name": "B", "word_count": 100, "keyword_density": 0.01, "keyword_coverage": 0.1},
        ],
        mention_totals={"A": 1, "B": 5},
        business_features=_business_features(),
        business_name="Acme",
        business_mention_total=0,
    )

    non_target = [r for r in rows if not r["is_target"]]
    assert non_target[0]["name"] == "B"
    assert non_target[1]["name"] == "A"


def test_unscraped_competitor_gets_placeholder_fields():
    rows = build_competitor_analysis(
        competitors=[{"name": "Unscraped"}],
        competitor_details=[],
        mention_totals={"Unscraped": 3},
        business_features=_business_features(),
        business_name="Acme",
        business_mention_total=0,
    )

    row = next(r for r in rows if r["name"] == "Unscraped")
    assert row["word_count"] is None
    assert "could not be scraped" in row["reason"]
    assert row["mentions"] == 3


def test_reason_cites_concrete_content_advantage():
    rows = build_competitor_analysis(
        competitors=[{"name": "BigContent"}],
        competitor_details=[
            {"name": "BigContent", "word_count": 2000, "keyword_density": 0.05, "keyword_coverage": 0.9}
        ],
        mention_totals={"BigContent": 4},
        business_features=_business_features(word_count=400.0, keyword_density=0.02, keyword_coverage=0.4),
        business_name="Acme",
        business_mention_total=0,
    )

    row = next(r for r in rows if r["name"] == "BigContent")
    assert "more content" in row["reason"]
    assert "2000" in row["reason"]


def test_reason_falls_back_when_no_advantage_found():
    rows = build_competitor_analysis(
        competitors=[{"name": "SimilarSite"}],
        competitor_details=[
            {"name": "SimilarSite", "word_count": 400, "keyword_density": 0.02, "keyword_coverage": 0.4}
        ],
        mention_totals={"SimilarSite": 3},
        business_features=_business_features(word_count=400.0, keyword_density=0.02, keyword_coverage=0.4),
        business_name="Acme",
        business_mention_total=0,
    )

    row = next(r for r in rows if r["name"] == "SimilarSite")
    assert "No clear content advantage" in row["reason"]
