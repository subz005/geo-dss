from pipeline.stability import run_stability_check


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
