# scripts/show_trained_model.py
"""Prints the trained model's actual contents in human-readable form.

trained_model.joblib is a binary file -- scikit-learn's own serialization
format for a fitted Pipeline object -- so it can never open meaningfully in
a text editor (VS Code's "not displayed" warning is expected, not a bug).
This script loads it the normal way and prints exactly what's inside, for
demonstrating to a supervisor that a real, working model is actually saved
there, not just claimed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.joblib"

data = joblib.load(MODEL_PATH)
model = data["model"]
feature_names = data["feature_names"]

print(f"Loaded from: {MODEL_PATH}")
print(f"Saved object type: {type(data).__name__} with keys {list(data.keys())}")
print()
print(f"Pipeline steps: {list(model.named_steps.keys())}")
print()

logistic_regression = model.named_steps["logisticregression"]
print(f"Model class: {type(logistic_regression).__name__}")
print(f"Number of input features: {logistic_regression.n_features_in_}")
print()

print("Learned coefficients (one per feature, in the order they were trained on):")
for name, coef in zip(feature_names, logistic_regression.coef_[0]):
    direction = "increases" if coef > 0 else "decreases"
    print(f"  {name:20s} coefficient = {coef:+.4f}   ({direction} predicted mention probability)")

print()
print(f"Intercept: {logistic_regression.intercept_[0]:+.4f}")
print()

# A quick live demo: run one made-up example through the real, loaded model.
example = [[0.7, 0.6, 0.5, 0.8, 0.4]]  # one value per feature, in feature_names order
probability = model.predict_proba(example)[0][1]
print("Live demo -- running one example feature vector through the loaded model:")
print(f"  Input features {feature_names}: {example[0]}")
print(f"  Predicted probability of being mentioned: {probability:.3f}")
