# pipeline/run_analysis.py
import json

from db.models import Business, Competitor, Run
from pipeline.assemble import build_feature_vector, to_model_vector
from pipeline.competitor_pool import get_competitors_for_sector
from pipeline.explainability import explain_score
from pipeline.gemini_client import generate_text
from pipeline.qualitative import generate_qualitative_analysis
from pipeline.rescore import rescore_with_overrides  # noqa: F401  (re-exported for callers)
from pipeline.scoring import compute_geo_score
from pipeline.scraping import fetch_page
from pipeline.stability import run_stability_check
from pipeline.uplift import rank_recommendations_by_uplift


def run_full_analysis(
    business_name: str,
    sector: str,
    url: str,
    description: str,
    keywords: list[str],
    queries: list[str],
    session,
    pools: dict | None = None,
    fetch_fn=fetch_page,
    generate_fn=generate_text,
    zeroshot_classifier=None,
    semantic_model=None,
    artifact: dict | None = None,
) -> dict:
    competitors = get_competitors_for_sector(sector, pools=pools)

    business_text = fetch_fn(url, session=session)
    competitor_texts = [fetch_fn(c["url"], session=session) for c in competitors]

    features = build_feature_vector(
        business_text=business_text,
        competitor_texts=competitor_texts,
        keywords=keywords,
        queries=queries,
        zeroshot_classifier=zeroshot_classifier,
        semantic_model=semantic_model,
    )

    feature_vector = to_model_vector(features)
    geo_score = compute_geo_score(feature_vector, artifact=artifact)
    explanation = explain_score(feature_vector, artifact=artifact)

    stability_results = [
        run_stability_check(query, business_name, generate_fn=generate_fn)
        for query in queries
    ]

    qualitative = generate_qualitative_analysis(
        business_name, features, geo_score, generate_fn=generate_fn
    )
    ranked_recommendations = rank_recommendations_by_uplift(
        qualitative["recommendations"], features, artifact=artifact
    )

    report = {
        "business_name": business_name,
        "sector": sector,
        "url": url,
        "geo_score": geo_score,
        "explanation": explanation,
        "features": features,
        "stability_results": stability_results,
        "visibility_explanation": qualitative["visibility_explanation"],
        "recommendations": ranked_recommendations,
        "content_suggestions": qualitative["content_suggestions"],
        "competitors": [c["name"] for c in competitors],
    }

    business_record = Business(
        name=business_name,
        sector=sector,
        url=url,
        description=description,
        keywords=",".join(keywords),
    )
    for c in competitors:
        business_record.competitors.append(Competitor(name=c["name"], url=c["url"]))
    session.add(business_record)
    session.commit()

    run_record = Run(
        business_id=business_record.id,
        geo_score=geo_score,
        query_count=len(queries),
        report_json=json.dumps(report),
    )
    session.add(run_record)
    session.commit()

    report["run_id"] = run_record.id
    report["business_id"] = business_record.id
    return report
