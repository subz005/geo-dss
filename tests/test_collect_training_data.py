import csv
import tempfile
from pathlib import Path

import pytest

from ml.collect_training_data import (
    append_dataset_csv,
    collect_all_examples,
    load_existing_keys,
    write_dataset_csv,
)
from pipeline.gemini_client import QuotaExhaustedError


def test_collect_all_examples_iterates_all_sectors_and_businesses_and_queries():
    pools = {
        "electronics": [
            {"name": "Acme Cams", "url": "https://acme.test", "keywords": []},
            {"name": "Rival Cams", "url": "https://rival.test", "keywords": []},
        ],
    }
    templates = {"electronics": ["best dashcam", "cheap dashcam"]}

    calls = []

    def fake_build_example(business, competitors, query, session=None):
        calls.append((business["name"], [c["name"] for c in competitors], query))
        return {
            "business_name": business["name"],
            "sector": business["sector"],
            "query": query,
            "label": 1,
            "feature_vector": [0.0] * 5,
        }

    examples = collect_all_examples(pools=pools, templates=templates, build_example_fn=fake_build_example)

    assert len(examples) == 4
    assert ("Acme Cams", ["Rival Cams"], "best dashcam") in calls
    assert ("Rival Cams", ["Acme Cams"], "cheap dashcam") in calls


def test_collect_all_examples_skips_none_results():
    pools = {"electronics": [{"name": "Acme Cams", "url": "https://acme.test", "keywords": []}]}
    templates = {"electronics": ["best dashcam"]}

    def fake_build_example(business, competitors, query, session=None):
        return None

    examples = collect_all_examples(pools=pools, templates=templates, build_example_fn=fake_build_example)

    assert examples == []


def test_write_dataset_csv_produces_correct_header_and_rows():
    examples = [
        {
            "business_name": "Acme Cams", "sector": "electronics",
            "query": "best dashcam", "label": 1, "feature_vector": list(range(5)),
        },
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "dataset.csv"
        write_dataset_csv(examples, path=path)

        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

    assert rows[0][:4] == ["business_name", "sector", "query", "label"]
    assert rows[1][:4] == ["Acme Cams", "electronics", "best dashcam", "1"]
    assert len(rows[1]) == 4 + 5


def test_collect_all_examples_continues_after_one_business_raises():
    pools = {
        "electronics": [
            {"url": "https://acme.test"},
            {"name": "Rival Cams", "url": "https://rival.test", "keywords": []},
        ],
    }
    templates = {"electronics": ["best dashcam"]}

    def flaky_build_example(business, competitors, query, session=None):
        if "name" not in business:
            raise KeyError("name")
        return {
            "business_name": business["name"],
            "sector": business["sector"],
            "query": query,
            "label": 1,
            "feature_vector": [0.0] * 5,
        }

    examples = collect_all_examples(pools=pools, templates=templates, build_example_fn=flaky_build_example)

    assert len(examples) == 1
    assert examples[0]["business_name"] == "Rival Cams"


def test_write_dataset_csv_creates_parent_directory_if_missing():
    examples = [
        {
            "business_name": "Acme Cams", "sector": "electronics",
            "query": "best dashcam", "label": 1, "feature_vector": list(range(5)),
        },
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "nested" / "dataset.csv"
        write_dataset_csv(examples, path=path)

        assert path.exists()


def test_load_existing_keys_returns_empty_set_when_file_missing():
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "does_not_exist.csv"
        assert load_existing_keys(path=path) == set()


def test_load_existing_keys_returns_business_query_pairs_from_csv():
    examples = [
        {"business_name": "Acme Cams", "sector": "electronics", "query": "best dashcam",
         "label": 1, "feature_vector": list(range(5))},
        {"business_name": "Rival Cams", "sector": "electronics", "query": "cheap dashcam",
         "label": 0, "feature_vector": list(range(5))},
    ]
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "dataset.csv"
        write_dataset_csv(examples, path=path)

        keys = load_existing_keys(path=path)

    assert keys == {("Acme Cams", "best dashcam"), ("Rival Cams", "cheap dashcam")}


def test_collect_all_examples_stops_immediately_on_quota_exhausted_instead_of_skipping():
    pools = {
        "electronics": [
            {"name": "Acme Cams", "url": "https://acme.test", "keywords": []},
            {"name": "Rival Cams", "url": "https://rival.test", "keywords": []},
        ],
    }
    templates = {"electronics": ["best dashcam", "cheap dashcam"]}

    calls = []

    def quota_exhausted_after_first(business, competitors, query, session=None):
        calls.append((business["name"], query))
        if len(calls) == 1:
            return {
                "business_name": business["name"], "sector": business["sector"],
                "query": query, "label": 1, "feature_vector": [0.0] * 5,
            }
        raise QuotaExhaustedError("429 RESOURCE_EXHAUSTED")

    with pytest.raises(QuotaExhaustedError):
        collect_all_examples(
            pools=pools, templates=templates, build_example_fn=quota_exhausted_after_first,
        )

    # stopped after the second call raised -- never attempted the remaining 2 combinations
    assert len(calls) == 2


def test_collect_all_examples_skips_pairs_already_in_skip_keys():
    pools = {
        "electronics": [
            {"name": "Acme Cams", "url": "https://acme.test", "keywords": []},
            {"name": "Rival Cams", "url": "https://rival.test", "keywords": []},
        ],
    }
    templates = {"electronics": ["best dashcam", "cheap dashcam"]}

    def fake_build_example(business, competitors, query, session=None):
        return {
            "business_name": business["name"], "sector": business["sector"],
            "query": query, "label": 1, "feature_vector": [0.0] * 5,
        }

    examples = collect_all_examples(
        pools=pools, templates=templates, build_example_fn=fake_build_example,
        skip_keys={("Acme Cams", "best dashcam")},
    )

    collected_pairs = {(e["business_name"], e["query"]) for e in examples}
    assert len(examples) == 3
    assert ("Acme Cams", "best dashcam") not in collected_pairs
    assert ("Acme Cams", "cheap dashcam") in collected_pairs


def test_append_dataset_csv_adds_rows_without_disturbing_existing_ones():
    first_batch = [
        {"business_name": "Acme Cams", "sector": "electronics", "query": "best dashcam",
         "label": 1, "feature_vector": list(range(5))},
    ]
    second_batch = [
        {"business_name": "Rival Cams", "sector": "electronics", "query": "cheap dashcam",
         "label": 0, "feature_vector": list(range(5))},
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "dataset.csv"
        write_dataset_csv(first_batch, path=path)
        append_dataset_csv(second_batch, path=path)

        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

    assert rows[0][:4] == ["business_name", "sector", "query", "label"]
    assert rows[1][:4] == ["Acme Cams", "electronics", "best dashcam", "1"]
    assert rows[2][:4] == ["Rival Cams", "electronics", "cheap dashcam", "0"]
    assert len(rows) == 3


def test_append_dataset_csv_writes_header_when_file_does_not_exist_yet():
    examples = [
        {"business_name": "Acme Cams", "sector": "electronics", "query": "best dashcam",
         "label": 1, "feature_vector": list(range(5))},
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "dataset.csv"
        append_dataset_csv(examples, path=path)

        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

    assert rows[0][:4] == ["business_name", "sector", "query", "label"]
    assert rows[1][:4] == ["Acme Cams", "electronics", "best dashcam", "1"]
    assert len(rows) == 2
