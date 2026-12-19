# pipeline/run_analysis.py
import asyncio
import json

from db.models import Business, Competitor, Run
from pipeline.assemble import build_feature_vector
from pipeline.competitor_analysis import build_competitor_analysis
from pipeline.competitor_pool import get_competitors_for_sector
from pipeline.explainability import describe_score_meaning, explain_score
from pipeline.gemini_cache import cached_generate_text
from pipeline.llm_providers import get_available_platforms, get_primary_platform
from pipeline.qualitative import generate_qualitative_analysis
from pipeline.scoring import ai_visibility_estimate, compute_geo_score, score_category
from pipeline.scraping import fetch_page
from pipeline.stability import run_stability_checks_multi_platform_async
from pipeline.uplift import rank_recommendations_by_uplift


class SiteUnreachableError(Exception):
    """The business's own page could not be read, so any score would be made up."""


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
    generate_fn=None,
    platforms: list[tuple[str, object]] | None = None,
    zeroshot_classifier=None,
    semantic_model=None,
    business_id: int | None = None,
    user_id: int | None = None,
    custom_competitors: list[dict] | None = None,
) -> dict:
    # generate_fn=None (the default) means "use whatever platforms are
    # actually configured" — resolved from pipeline.llm_providers, which
    # checks GEMINI_API_KEY/OPENAI_API_KEY/ANTHROPIC_API_KEY/PERPLEXITY_API_KEY
    # and only activates the ones present. A caller that passes its own
    # generate_fn (as the tests do, with a fake) gets that exact function
    # used everywhere instead — the live multi-platform behavior never
    # kicks in for an explicit override, so existing callers/tests are
    # completely unaffected by this system supporting more platforms.
    using_default_platform = generate_fn is None
    if using_default_platform:
        primary_platform_name, generate_fn = get_primary_platform()
    else:
        primary_platform_name = "custom"
    if platforms is None:
        platforms = get_available_platforms() if using_default_platform else [("default", generate_fn)]
    # With no API key at all, the score is still computed and every AI sample
    # is reported as failed.
    platforms = platforms or [(primary_platform_name, generate_fn)]

    # A business-specified competitor set (Business Setup) takes precedence
    # over the curated sector pool — a user who names their own competitors
    # is benchmarked against exactly those, not a generic sector default.
    competitors = custom_competitors if custom_competitors else get_competitors_for_sector(sector, pools=pools)
    competitor_names = [c["name"] for c in competitors]

    business_text = fetch_fn(url, session=session)
    if not business_text:
        raise SiteUnreachableError(
            f"{url} could not be read, so nothing was scored or saved. Check the address. "
            "Some websites also block automated visitors."
        )
    competitor_texts = [fetch_fn(c["url"], session=session) for c in competitors]

    features = build_feature_vector(
        business_text=business_text,
        competitor_texts=competitor_texts,
        keywords=keywords,
        queries=queries,
        zeroshot_classifier=zeroshot_classifier,
        semantic_model=semantic_model,
        competitor_names=competitor_names,
    )

    geo_score = compute_geo_score(features)
    category = score_category(geo_score)
    visibility_estimate = ai_visibility_estimate(features)
    explanation = explain_score(features)
    score_meaning = describe_score_meaning(category, explanation)

    # Stability sampling deliberately does NOT go through the Gemini response
    # cache: it fires the same prompt sample_count times on purpose, to
    # measure response variance across independent live calls. Caching here
    # would collapse every sample to the first one, defeating the entire
    # point of stability scoring.
    #
    # All queries (and every sample within each query, across whichever
    # platforms are available) run concurrently rather than one call after
    # another — see pipeline.stability for why this is safe (each generate_fn
    # is a blocking I/O call parallelized via asyncio.to_thread), so a run's
    # total stability-sampling time is roughly one API call's latency instead
    # of queries × sample_count of them.
    stability_results = asyncio.run(
        run_stability_checks_multi_platform_async(
            queries, business_name, platforms=platforms, competitor_names=competitor_names
        )
    )

    business_mention_total = sum(r["mention_count"] for r in stability_results)
    competitor_mention_totals: dict[str, int] = {}
    for result in stability_results:
        for name, count in result["competitor_mentions"].items():
            competitor_mention_totals[name] = competitor_mention_totals.get(name, 0) + count

    competitor_analysis = build_competitor_analysis(
        competitors=competitors,
        competitor_details=features.get("competitor_details", []),
        mention_totals=competitor_mention_totals,
        business_features=features,
        business_name=business_name,
        business_mention_total=business_mention_total,
    )

    # The qualitative-analysis call, unlike stability sampling, is meant to be
    # reused: re-analyzing the same business or regenerating its PDF should
    # not require a fresh call to whichever platform answered last time.
    # model_name is threaded through so the cache key is scoped per platform
    # -- without it, switching from Gemini to a fallback platform (e.g. Groq)
    # could silently replay a stale Gemini answer for a matching prompt, or
    # vice versa, since the two platforms would otherwise share one cache key.
    def _cached_qualitative_generate(prompt: str) -> str | None:
        return cached_generate_text(
            prompt, session=session, generate_fn=generate_fn, model_name=primary_platform_name
        )

    qualitative = generate_qualitative_analysis(
        business_name, features, geo_score, generate_fn=_cached_qualitative_generate
    )
    ranked_recommendations = rank_recommendations_by_uplift(
        qualitative["recommendations"], features
    )

    report = {
        "business_name": business_name,
        "sector": sector,
        "url": url,
        "geo_score": geo_score,
        "category": category,
        "ai_visibility_estimate": visibility_estimate,
        "explanation": explanation,
        "score_meaning": score_meaning,
        "features": features,
        "stability_results": stability_results,
        "visibility_explanation": qualitative["visibility_explanation"],
        "recommendations": ranked_recommendations,
        "content_suggestions": qualitative["content_suggestions"],
        "competitors": competitor_names,
        "competitor_analysis": competitor_analysis,
        # Not surfaced in the UI (app/report_view.py never reads this key) —
        # kept in the stored report_json as an audit trail of which LLM
        # platform(s) actually answered this run's stability sampling.
        "platforms_queried": [name for name, _ in platforms],
    }

    # A business_id is passed once Business Setup has already saved this
    # business to the caller's account; falling back to a (user_id, name, url)
    # lookup keeps this function usable directly (as the tests do) without an
    # explicit id, while still never matching another account's business.
    if business_id is not None:
        business_record = session.query(Business).filter_by(id=business_id).first()
    else:
        business_record = (
            session.query(Business)
            .filter_by(user_id=user_id, name=business_name, url=url)
            .first()
        )
    if business_record is None:
        business_record = Business(
            user_id=user_id,
            name=business_name,
            sector=sector,
            url=url,
            description=description,
            keywords=",".join(keywords),
            queries="\n".join(queries),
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
