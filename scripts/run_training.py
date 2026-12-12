# scripts/run_training.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.train_model import (
    compare_weights_to_asserted,
    cross_validate_model,
    load_dataset,
    save_model,
    train_and_evaluate,
)


def main():
    X, y, groups = load_dataset()
    result = train_and_evaluate(X, y, groups=groups)
    save_model(result["model"], result["metrics"])

    print("Training complete (single held-out split -- this is the deployed model).")
    m = result["metrics"]
    print(f"Accuracy: {m['accuracy']:.3f}  Precision: {m['precision']:.3f}  "
          f"Recall: {m['recall']:.3f}  F1: {m['f1']:.3f}")
    if m["auc"] is not None:
        print(f"AUC: {m['auc']:.3f}")
    print(f"Confusion matrix: {m['confusion_matrix']}")
    print(f"Class balance: {m['class_balance']}")

    if m["tuned_threshold"] is not None:
        print("\nMetrics at the default 0.5 threshold vs. a class-appropriate tuned "
              "threshold (diagnostic only -- tuned on this same held-out set, not a "
              "separately validated deployment threshold):")
        for label, key in [("Max-F1 threshold  ", "max_f1"), ("Youden's J threshold", "youden_j")]:
            t = m["tuned_threshold"][key]
            print(f"  {label} ({t['threshold']:.3f}): accuracy={t['accuracy']:.3f} "
                  f"precision={t['precision']:.3f} recall={t['recall']:.3f} f1={t['f1']:.3f}")

    print("\nSame split, with class_weight='balanced' (reported comparison -- "
          "the deployed model above is unchanged):")
    balanced = train_and_evaluate(X, y, groups=groups, class_weight="balanced")["metrics"]
    print(f"Accuracy: {balanced['accuracy']:.3f}  Precision: {balanced['precision']:.3f}  "
          f"Recall: {balanced['recall']:.3f}  F1: {balanced['f1']:.3f}")
    if balanced["auc"] is not None:
        print(f"AUC: {balanced['auc']:.3f}")
    print(f"Confusion matrix: {balanced['confusion_matrix']}")

    print("\nLearned weights vs. the live scorer's asserted weights:")
    comparison = compare_weights_to_asserted(result["model"])
    for name, values in comparison.items():
        print(
            f"  {name:20s} asserted={values['asserted_weight']:5.1f}  "
            f"learned={values['learned_weight']:5.1f}"
        )
    print(
        "\n(The live GEO Score still uses the asserted weights above — this "
        "comparison is a reported validation, not a change to the scorer.)"
    )

    n_groups = len(set(groups.tolist()))
    n_splits = min(5, n_groups)
    print(f"\nCross-validation ({n_splits}-fold, grouped by business) -- how much "
          "does the single split above move under a different one?")
    cv = cross_validate_model(X, y, groups, n_splits=n_splits)
    print(f"AUC:      {cv['auc_mean']:.3f} +/- {cv['auc_std']:.3f}  "
          f"(range {min(m['auc'] for m in cv['fold_metrics']):.3f}-"
          f"{max(m['auc'] for m in cv['fold_metrics']):.3f}, "
          f"{cv['n_splits_used']}/{cv['n_splits_requested']} folds usable)")
    print(f"Accuracy: {cv['accuracy_mean']:.3f} +/- {cv['accuracy_std']:.3f}")


if __name__ == "__main__":
    main()
