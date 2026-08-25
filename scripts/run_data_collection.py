import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.session import make_session_factory
from ml.collect_training_data import collect_all_examples, write_dataset_csv


def main():
    Session = make_session_factory()
    session = Session()

    examples = collect_all_examples(session=session)
    write_dataset_csv(examples)

    positive = sum(1 for e in examples if e["label"] == 1)
    print(f"Collected {len(examples)} labeled examples.")
    print(f"Positive (mentioned): {positive}, Negative (not mentioned): {len(examples) - positive}")


if __name__ == "__main__":
    main()
