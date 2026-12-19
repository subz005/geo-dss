import asyncio

from pipeline.gemini_client import QuotaExhaustedError, generate_text
from pipeline.mention_detection import is_business_mentioned

DEFAULT_STABILITY_SAMPLES = 3


def _build_prompt(query: str) -> str:
    return (
        f'A consumer is searching for recommendations. Query: "{query}"\n'
        "Provide a natural, conversational recommendation response as if you were "
        "a helpful AI assistant recommending real businesses/products."
    )


def _sample_or_none(generate_fn, prompt: str) -> str | None:
    """Runs one sample, treating a quota-exhausted platform the same as any
    other failed sample (None) rather than letting it propagate and abort
    the whole analysis via asyncio.gather. Live-run stability sampling
    should degrade one missing data point at a time, not fail outright --
    unlike ml/collect_training_data.py, which deliberately lets this same
    exception stop a whole offline collection run early (see
    QuotaExhaustedError's docstring)."""
    try:
        return generate_fn(prompt)
    except QuotaExhaustedError:
        return None


def _summarize_samples(
    query: str, sample_count: int, responses: list, business_name: str, competitor_names: list[str]
) -> dict:
    mention_count = 0
    failed_sample_count = 0
    competitor_mentions = {name: 0 for name in competitor_names}

    for response_text in responses:
        if response_text is None:
            failed_sample_count += 1
            continue
        if is_business_mentioned(response_text, business_name):
            mention_count += 1
        for name in competitor_names:
            if is_business_mentioned(response_text, name):
                competitor_mentions[name] += 1

    successful_sample_count = sample_count - failed_sample_count
    consistency_score = (
        mention_count / successful_sample_count if successful_sample_count else 0.0
    )

    return {
        "query": query,
        "sample_count": sample_count,
        "mention_count": mention_count,
        "failed_sample_count": failed_sample_count,
        "consistency_score": consistency_score,
        "responses": list(responses),
        "competitor_mentions": competitor_mentions,
    }


def describe_mentions(result: dict) -> str:
    """A failed sample says nothing about the business, so it is left out of the count."""
    answered = result["sample_count"] - result.get("failed_sample_count", 0)
    return f"{result['mention_count']} / {answered} answers" if answered else "No AI answer"


async def _run_stability_check_async(
    query: str,
    business_name: str,
    sample_count: int,
    generate_fn,
    competitor_names: list[str],
) -> dict:
    """Fires sample_count calls to generate_fn concurrently — generate_fn is a
    blocking, I/O-bound call (an HTTP request to an LLM API under the hood),
    so asyncio.to_thread lets sample_count of them run in parallel instead of
    one after another, without requiring generate_fn itself to be async."""
    prompt = _build_prompt(query)
    responses = await asyncio.gather(
        *[asyncio.to_thread(_sample_or_none, generate_fn, prompt) for _ in range(sample_count)]
    )
    return _summarize_samples(query, sample_count, responses, business_name, competitor_names)


def run_stability_check(
    query: str,
    business_name: str,
    sample_count: int = DEFAULT_STABILITY_SAMPLES,
    generate_fn=generate_text,
    competitor_names: list[str] | None = None,
) -> dict:
    """Samples generate_fn sample_count times for one query and reports how
    consistently business_name gets mentioned. Public signature and return
    shape are unchanged from before this was parallelized — the concurrency
    (see _run_stability_check_async) is an internal implementation detail,
    so existing callers and tests don't need to know or care about it."""
    return asyncio.run(
        _run_stability_check_async(
            query, business_name, sample_count, generate_fn, competitor_names or []
        )
    )


async def run_stability_checks_async(
    queries: list[str],
    business_name: str,
    sample_count: int = DEFAULT_STABILITY_SAMPLES,
    generate_fn=generate_text,
    competitor_names: list[str] | None = None,
) -> list[dict]:
    """Single-platform batch: runs stability checks for every query
    concurrently (and, within each query, every sample concurrently too)
    against one generate_fn."""
    competitor_names = competitor_names or []
    return list(
        await asyncio.gather(
            *[
                _run_stability_check_async(
                    query, business_name, sample_count, generate_fn, competitor_names
                )
                for query in queries
            ]
        )
    )


def _distribute_samples_across_platforms(sample_count: int, platforms: list[tuple[str, object]]) -> list:
    """Round-robin assigns each of sample_count total samples to one of the
    available (name, generate_fn) platforms. Total API calls per query stays
    sample_count regardless of how many platforms are configured — adding a
    platform diversifies *where* samples come from rather than multiplying
    cost, which matters since a run's cost has to stay whatever the operator
    can actually afford."""
    return [platforms[i % len(platforms)] for i in range(sample_count)]


async def _run_stability_check_multi_platform_async(
    query: str,
    business_name: str,
    sample_count: int,
    platforms: list[tuple[str, object]],
    competitor_names: list[str],
) -> dict:
    prompt = _build_prompt(query)
    assigned = _distribute_samples_across_platforms(sample_count, platforms)
    responses = await asyncio.gather(
        *[asyncio.to_thread(_sample_or_none, generate_fn, prompt) for _, generate_fn in assigned]
    )
    result = _summarize_samples(query, sample_count, responses, business_name, competitor_names)
    # Not surfaced in the UI (see app/report_view.py) — kept in the stored
    # report_json purely as an audit trail of which platform(s) actually
    # answered each sample, for later analysis (e.g. per-platform mention
    # comparison in the FYP's Results chapter).
    result["platforms_sampled"] = [name for name, _ in assigned]
    return result


async def run_stability_checks_multi_platform_async(
    queries: list[str],
    business_name: str,
    platforms: list[tuple[str, object]],
    sample_count: int = DEFAULT_STABILITY_SAMPLES,
    competitor_names: list[str] | None = None,
) -> list[dict]:
    """Multi-platform batch used by pipeline.run_analysis — platforms is
    whatever pipeline.llm_providers.get_available_platforms() returns for
    this environment (just Gemini if that's the only key configured, more if
    more are set). Falls back to plain run_stability_checks_async behavior
    when only one platform is available, so a Gemini-only deployment sees no
    difference from before this existed."""
    competitor_names = competitor_names or []
    return list(
        await asyncio.gather(
            *[
                _run_stability_check_multi_platform_async(
                    query, business_name, sample_count, platforms, competitor_names
                )
                for query in queries
            ]
        )
    )
