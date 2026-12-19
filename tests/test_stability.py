import asyncio

from pipeline.gemini_client import QuotaExhaustedError
from pipeline.stability import run_stability_check, run_stability_checks_multi_platform_async


def test_run_stability_check_computes_consistency_score():
    responses = iter([
        "I recommend Acme Cams for great dashcams.",
        "Rival Cams is a solid choice.",
        "Acme Cams also has good reviews.",
    ])

    def fake_generate(prompt):
        return next(responses)

    result = run_stability_check("best dashcam", "Acme Cams", sample_count=3, generate_fn=fake_generate)

    assert result["sample_count"] == 3
    assert result["mention_count"] == 2
    assert result["consistency_score"] == 2 / 3
    assert len(result["responses"]) == 3


def test_run_stability_check_handles_failed_generation_gracefully():
    def fake_generate(prompt):
        return None

    result = run_stability_check("best dashcam", "Acme Cams", sample_count=2, generate_fn=fake_generate)

    assert result["mention_count"] == 0
    assert result["consistency_score"] == 0.0


def test_run_stability_check_computes_consistency_over_successful_samples_only():
    responses = iter([
        "I recommend Acme Cams for great dashcams.",
        None,
        "Acme Cams also has good reviews.",
    ])

    def fake_generate(prompt):
        return next(responses)

    result = run_stability_check("best dashcam", "Acme Cams", sample_count=3, generate_fn=fake_generate)

    assert result["failed_sample_count"] == 1
    assert result["mention_count"] == 2
    assert result["consistency_score"] == 1.0


def test_run_stability_check_defaults_to_three_samples():
    call_count = {"count": 0}

    def fake_generate(prompt):
        call_count["count"] += 1
        return "no relevant mention here"

    run_stability_check("best dashcam", "Acme Cams", generate_fn=fake_generate)

    assert call_count["count"] == 3


def test_run_stability_check_tallies_competitor_mentions():
    responses = iter([
        "I recommend Acme Cams for great dashcams.",
        "Rival Cams is a solid choice, or try Other Cams.",
        "Rival Cams again is great.",
    ])

    def fake_generate(prompt):
        return next(responses)

    result = run_stability_check(
        "best dashcam", "Acme Cams", sample_count=3, generate_fn=fake_generate,
        competitor_names=["Rival Cams", "Other Cams", "Unmentioned Co"],
    )

    assert result["competitor_mentions"] == {"Rival Cams": 2, "Other Cams": 1, "Unmentioned Co": 0}


def test_run_stability_check_defaults_competitor_mentions_to_empty_dict():
    result = run_stability_check(
        "best dashcam", "Acme Cams", sample_count=1, generate_fn=lambda p: "some response"
    )

    assert result["competitor_mentions"] == {}


def test_run_stability_check_treats_quota_exhausted_as_a_failed_sample_not_a_crash():
    responses = iter([
        "I recommend Acme Cams for great dashcams.",
        QuotaExhaustedError("429 RESOURCE_EXHAUSTED"),
        "Acme Cams also has good reviews.",
    ])

    def fake_generate(prompt):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    result = run_stability_check("best dashcam", "Acme Cams", sample_count=3, generate_fn=fake_generate)

    assert result["failed_sample_count"] == 1
    assert result["mention_count"] == 2
    assert result["consistency_score"] == 1.0


def test_multi_platform_survives_one_platform_hitting_quota():
    def failing_platform(prompt):
        raise QuotaExhaustedError("429 RESOURCE_EXHAUSTED")

    def working_platform(prompt):
        return "I recommend Acme Cams for great dashcams."

    platforms = [("gemini", failing_platform), ("openai", working_platform)]

    result = asyncio.run(
        run_stability_checks_multi_platform_async(
            ["best dashcam"], "Acme Cams", platforms=platforms, sample_count=2,
        )
    )

    assert result[0]["failed_sample_count"] == 1
    assert result[0]["mention_count"] == 1


def test_multi_platform_with_one_platform_behaves_like_single_platform():
    calls = {"count": 0}

    def fake_generate(prompt):
        calls["count"] += 1
        return "I recommend Acme Cams for great dashcams."

    results = asyncio.run(
        run_stability_checks_multi_platform_async(
            ["best dashcam"], "Acme Cams", platforms=[("gemini", fake_generate)], sample_count=3,
        )
    )

    assert len(results) == 1
    assert results[0]["sample_count"] == 3
    assert results[0]["mention_count"] == 3
    assert calls["count"] == 3
    assert results[0]["platforms_sampled"] == ["gemini", "gemini", "gemini"]


def test_multi_platform_distributes_samples_round_robin_across_platforms():
    def make_platform(name, mentions):
        def fn(prompt):
            return f"I recommend {mentions}." if mentions else "No relevant mention here."
        return (name, fn)

    platforms = [
        make_platform("gemini", "Acme Cams"),
        make_platform("openai", None),
    ]

    result = asyncio.run(
        run_stability_checks_multi_platform_async(
            ["best dashcam"], "Acme Cams", platforms=platforms, sample_count=4,
        )
    )

    # Round-robin over 2 platforms for 4 samples: gemini, openai, gemini, openai
    assert result[0]["platforms_sampled"] == ["gemini", "openai", "gemini", "openai"]
    assert result[0]["mention_count"] == 2  # only the two "gemini" samples mention Acme Cams
    assert result[0]["sample_count"] == 4


def test_multi_platform_total_sample_count_does_not_grow_with_more_platforms():
    call_counts = {"gemini": 0, "openai": 0, "anthropic": 0}

    def make_platform(name):
        def fn(prompt):
            call_counts[name] += 1
            return "no relevant mention here"
        return (name, fn)

    platforms = [make_platform(n) for n in call_counts]

    asyncio.run(
        run_stability_checks_multi_platform_async(
            ["best dashcam"], "Acme Cams", platforms=platforms, sample_count=3,
        )
    )

    # 3 total samples distributed across 3 platforms, not 3 samples EACH.
    assert sum(call_counts.values()) == 3


def test_failed_samples_are_not_described_as_answers():
    from pipeline.stability import describe_mentions

    assert describe_mentions({"mention_count": 1, "sample_count": 3, "failed_sample_count": 1}) == "1 / 2 answers"
    assert describe_mentions({"mention_count": 0, "sample_count": 3, "failed_sample_count": 3}) == "No AI answer"
    assert describe_mentions({"mention_count": 2, "sample_count": 3}) == "2 / 3 answers"
