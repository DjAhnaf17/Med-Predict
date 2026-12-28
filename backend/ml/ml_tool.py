"""Rank model outputs for development use only."""
from functools import lru_cache
import warnings

import joblib
from backend.config import PORTABLE_ASSETS
from backend.portable import index


from .features import MODEL_PATH, normalize


@lru_cache(maxsize=2)
def _load_cached_bundle(model_path_str: str, mtime_ns: int):
    _ = mtime_ns
    return joblib.load(model_path_str)


def predict_disease_ml(symptoms: list[str], top_k: int = 5, *, strict: bool = False) -> list[dict]:
    """Rank probabilities across all classes. Ignore unknown symptoms if any match."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(symptoms, list) or not all(isinstance(s, str) for s in symptoms):
        raise TypeError("symptoms must be a list of strings")
    if PORTABLE_ASSETS:
        model = index()
        supplied = set(map(normalize, symptoms))
        known = supplied.intersection(model.terms)
        if not known or (strict and supplied != known):
            raise ValueError("Unrecognized symptom in input")
        probabilities = model.probabilities(known)
        return [{"disease": model.labels[i], "probability": float(probabilities[i])}
                for i in probabilities.argsort()[::-1][:top_k]]
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run python backend/ml/train_model.py first.")
    mtime_ns = MODEL_PATH.stat().st_mtime_ns
    bundle = _load_cached_bundle(str(MODEL_PATH), mtime_ns)
    encoder = bundle["symptom_encoder"]
    known = set(map(normalize, symptoms)).intersection(encoder.classes_)
    if not known:
        raise ValueError("No recognized symptoms supplied")
    if strict and set(map(normalize, symptoms)) != known:
        raise ValueError("Unrecognized symptom in input")
    if bundle["synthetic"]:
        warnings.warn("Synthetic demo model. Scores have no clinical validity.", stacklevel=2)
    probabilities = bundle["model"].predict_proba(encoder.transform([known]))[0]
    labels = bundle["label_encoder"].classes_
    return [{"disease": str(labels[i]), "probability": float(probabilities[i])}
            for i in probabilities.argsort()[::-1][:top_k]]
