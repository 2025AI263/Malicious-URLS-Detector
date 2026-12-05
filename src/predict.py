"""
predict.py
----------
Saved model load karke ek URL ka verdict do.

Run:
    python -m src.predict "http://paypa1-secure-login.xyz/verify"
"""
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


@lru_cache(maxsize=1)
def load_model(path: str = str(MODEL_PATH)):
    model_file = Path(path)
    if not model_file.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_file}\n"
            "Run training first: python -m src.train --data data/malicious_phish.csv"
        )
    return joblib.load(model_file)


def _malicious_probability(model, X) -> float:
    """Class label 1 ko malicious samajh kar usi ki probability return karo."""
    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
    classes = getattr(clf, "classes_", None)

    if classes is None:
        raise ValueError("Loaded model does not expose class labels. Retrain the model.")

    malicious_indices = np.flatnonzero(np.asarray(classes) == 1)
    if len(malicious_indices) != 1:
        raise ValueError(
            f"Expected binary labels 0=benign and 1=malicious; model classes are {classes!r}. "
            "Check src/data.py label mapping and retrain."
        )

    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X)[0, int(malicious_indices[0])])

    if hasattr(model, "decision_function"):
        # sklearn binary decision_function score is positive for classes_[1].
        score = float(np.ravel(model.decision_function(X))[0])
        return float(1.0 / (1.0 + np.exp(-score if malicious_indices[0] == 1 else score)))

    raise TypeError("Model supports neither predict_proba nor decision_function.")


def predict_url(url: str, threshold: float = 0.5) -> dict:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please enter a non-empty URL.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    model = load_model()
    X = pd.DataFrame({"url": [url.strip()]})
    prob = _malicious_probability(model, X)

    return {
        "url": url.strip(),
        "malicious_probability": round(prob, 4),
        "verdict": "MALICIOUS" if prob >= threshold else "BENIGN",
        "threshold": threshold,
    }


if __name__ == "__main__":
    model = load_model()
    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
    print(f"Model file: {MODEL_PATH}")
    print(f"Model classes: {getattr(clf, 'classes_', 'unknown')}")
    urls = sys.argv[1:] or [
        "http://paypa1-secure-login.xyz/verify",
        "https://www.google.com",
    ]
    for url in urls:
        print(predict_url(url))
