"""Verify exported assets against the original classifier before deployment."""
import sys
import joblib
import numpy as np
import pandas as pd

from backend.ml.features import MODEL_PATH, ROOT
from backend.ml.train_model import parse_data
from backend.portable import Index
from backend.rag.disease_index import records, disease_id


def verify(path):
    index = Index(path)
    bundle = joblib.load(MODEL_PATH)
    inputs, _ = parse_data(pd.read_csv(ROOT / "data/raw/dataset.csv"))
    cases = list(set(map(frozenset, inputs)))
    expected = bundle["model"].predict_proba(bundle["symptom_encoder"].transform(cases))
    actual = np.stack([index.probabilities(case) for case in cases])
    np.testing.assert_allclose(expected, actual, atol=1e-6)
    np.testing.assert_array_equal(expected.argmax(axis=1), actual.argmax(axis=1))
    sources = {r["source"]: r["description"] for r in records()}
    for record in index.records:
        text = sources[record["source"]]
        choice = record["choice"]
        assert record["description"] == text
        if choice:
            assert choice["source"] == record["source"] and choice["excerpt"] and choice["excerpt"] in text
    for terms, scores in zip(cases, actual):
        labels = [index.labels[i] for i in scores.argsort()[::-1][:5]]
        hits = index.search(terms, labels, disease_id)
        assert len(hits) == 5 and all(np.isfinite(r["distance"]) for r in hits)
    print(len(cases), "combinations verified, maximum score difference", abs(actual - expected).max())


if __name__ == "__main__":
    verify(sys.argv[1])
