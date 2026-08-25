# scripts/run_training.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.train_model import load_dataset, save_model, train_and_evaluate


def main():
    X, y, groups = load_dataset()
    result = train_and_evaluate(X, y, groups=groups)
    save_model(result["model"], result["metrics"])

    print("Training complete.")
    print(f"Accuracy: {result['metrics']['accuracy']:.3f}")
    if result["metrics"]["auc"] is not None:
        print(f"AUC: {result['metrics']['auc']:.3f}")
    print(f"Confusion matrix: {result['metrics']['confusion_matrix']}")
    print(f"Class balance: {result['metrics']['class_balance']}")


if __name__ == "__main__":
    main()
