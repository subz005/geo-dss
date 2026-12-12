import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.session import make_session_factory
from ml.collect_training_data import DATASET_PATH, append_dataset_csv, collect_all_examples, load_existing_keys


def main():
    Session = make_session_factory()
    session = Session()

    existing_keys = load_existing_keys()
    print(f"{len(existing_keys)} (business, query) pairs already collected in {DATASET_PATH.name}; "
          "skipping those and only spending quota on the rest.")

    examples = collect_all_examples(session=session, skip_keys=existing_keys)
    append_dataset_csv(examples)

    positive = sum(1 for e in examples if e["label"] == 1)
    print(f"Collected {len(examples)} NEW labeled examples this run.")
    print(f"Positive (mentioned): {positive}, Negative (not mentioned): {len(examples) - positive}")
    print(f"Total in {DATASET_PATH.name} now: {len(existing_keys) + len(examples)} "
          f"(if this run stopped early due to quota, rerun later with a fresh key to pick up the rest).")


if __name__ == "__main__":
    main()
