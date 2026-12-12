# ml/collect_training_data.py
import csv
import logging
from pathlib import Path

from pipeline.assemble import MODEL_FEATURE_NAMES
from pipeline.competitor_pool import load_competitor_pools
from pipeline.gemini_client import QuotaExhaustedError
from pipeline.query_templates import load_query_templates
from ml.build_example import build_labeled_example

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "training_dataset.csv"
FEATURE_COUNT = len(MODEL_FEATURE_NAMES)

logger = logging.getLogger(__name__)


def load_existing_keys(path: Path = DATASET_PATH) -> set[tuple[str, str]]:
    """Returns the (business_name, query) pairs already present in a
    previously-collected dataset CSV, so a later collection run can skip
    them instead of re-spending API quota on examples it already has.
    Returns an empty set if the file doesn't exist yet."""
    if not path.exists():
        return set()

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {(row["business_name"], row["query"]) for row in reader}


def collect_all_examples(
    pools: dict | None = None,
    templates: dict | None = None,
    session=None,
    build_example_fn=build_labeled_example,
    skip_keys: set[tuple[str, str]] | None = None,
) -> list[dict]:
    pools = pools if pools is not None else load_competitor_pools()
    templates = templates if templates is not None else load_query_templates()
    skip_keys = skip_keys or set()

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
                if (business.get("name"), query) in skip_keys:
                    continue
                try:
                    example = build_example_fn(
                        business_with_sector, competitors, query, session=session
                    )
                except QuotaExhaustedError:
                    logger.error(
                        "Gemini quota exhausted after %d examples this run; stopping "
                        "immediately instead of retrying every remaining example. "
                        "Already-collected samples are cached -- swap the API key and "
                        "rerun to continue from here.",
                        len(examples),
                    )
                    raise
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


def append_dataset_csv(examples: list[dict], path: Path = DATASET_PATH) -> None:
    """Adds new examples to an existing dataset CSV without disturbing the
    rows already there, so a collection run interrupted by API quota can be
    resumed later (with a different key, or the next day) and only spend
    quota on genuinely new (business, query) pairs. Writes a fresh file with
    a header if the path doesn't exist yet, matching write_dataset_csv()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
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
