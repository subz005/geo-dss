# ml/collect_training_data.py
import csv
import logging
from pathlib import Path

from pipeline.assemble import MODEL_FEATURE_NAMES
from pipeline.competitor_pool import load_competitor_pools
from pipeline.query_templates import load_query_templates
from ml.build_example import build_labeled_example

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "training_dataset.csv"
FEATURE_COUNT = len(MODEL_FEATURE_NAMES)

logger = logging.getLogger(__name__)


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
        if not queries:
            logger.warning(
                "Sector '%s' has no query templates; contributing 0 examples.", sector
            )
        for i, business in enumerate(businesses):
            competitors = [b for j, b in enumerate(businesses) if j != i]
            business_with_sector = {**business, "sector": sector}
            for query in queries:
                try:
                    example = build_example_fn(
                        business_with_sector, competitors, query, session=session
                    )
                except Exception:
                    logger.warning(
                        "Skipping example for business=%r query=%r due to an error.",
                        business_with_sector.get("name"), query, exc_info=True,
                    )
                    continue
                if example is not None:
                    examples.append(example)

    return examples


def write_dataset_csv(examples: list[dict], path: Path = DATASET_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
