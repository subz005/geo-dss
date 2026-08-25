import csv
import tempfile
from pathlib import Path

from ml.collect_training_data import collect_all_examples, write_dataset_csv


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
            "feature_vector": [0.0] * 13,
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
            "query": "best dashcam", "label": 1, "feature_vector": list(range(13)),
        },
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "dataset.csv"
        write_dataset_csv(examples, path=path)

        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

    assert rows[0][:4] == ["business_name", "sector", "query", "label"]
    assert rows[1][:4] == ["Acme Cams", "electronics", "best dashcam", "1"]
    assert len(rows[1]) == 4 + 13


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
            "feature_vector": [0.0] * 13,
        }

    examples = collect_all_examples(pools=pools, templates=templates, build_example_fn=flaky_build_example)

    assert len(examples) == 1
    assert examples[0]["business_name"] == "Rival Cams"


def test_write_dataset_csv_creates_parent_directory_if_missing():
    examples = [
        {
            "business_name": "Acme Cams", "sector": "electronics",
            "query": "best dashcam", "label": 1, "feature_vector": list(range(13)),
        },
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "nested" / "dataset.csv"
        write_dataset_csv(examples, path=path)

        assert path.exists()
