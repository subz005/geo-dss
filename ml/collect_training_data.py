import csv
from pathlib import Path

from pipeline.competitor_pool import load_competitor_pools
from pipeline.query_templates import load_query_templates
from ml.build_example import build_labeled_example

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "training_dataset.csv"
FEATURE_COUNT = 13


def collect_all_examples(
    pools: dict | None = None,
    templates: dict | None = None,
    session=None,
    build_example_fn=build_labeled_example,
) -> list[dict]:
    pools = pools if pools is not None else load_competitor_pools()
    templates = templates if templates is not None else load_query_templates()

    examples = []
    for sector, businesses in pools.items():
        queries = templates.get(sector, [])
        for i, business in enumerate(businesses):
            competitors = [b for j, b in enumerate(businesses) if j != i]
            business_with_sector = {**business, "sector": sector}
            for query in queries:
                example = build_example_fn(business_with_sector, competitors, query, session=session)
                if example is not None:
                    examples.append(example)

    return examples


def write_dataset_csv(examples: list[dict], path: Path = DATASET_PATH) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["business_name", "sector", "query", "label"] + [
            f"feature_{i}" for i in range(FEATURE_COUNT)
        ]
        writer.writerow(header)
        for example in examples:
            writer.writerow(
                [
                    example["business_name"],
                    example["sector"],
                    example["query"],
                    example["label"],
                    *example["feature_vector"],
                ]
            )
