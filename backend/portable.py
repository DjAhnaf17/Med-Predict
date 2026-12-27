"""Read-only CPU inference for the exported binary-feature XGBoost model."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.config import PORTABLE_ASSETS


class Index:
    def __init__(self, directory):
        root = Path(directory)
        model = json.loads((root / "trees.json").read_text())
        self.terms = model["terms"]
        self.labels = model["labels"]
        self.trees = model["trees"]
        self.base = np.broadcast_to(np.float32(model["base"]), (len(self.labels),))
        refs = json.loads((root / "references.json").read_text())
        self.records = refs["records"]
        self.model = refs["model"]
        with np.load(root / "vectors.npz", allow_pickle=False) as vectors:
            self.docs = vectors["docs"]
            self.vectors = dict(zip(self.terms, vectors["terms"], strict=True))
        if len(self.docs) != len(self.records) or len(self.records) != len(self.labels):
            raise ValueError("Incomplete retrieval index")

    def probabilities(self, known):
        # Dense MultiLabelBinarizer inputs are always 0 or 1, never missing.
        values = [int(t in known) for t in self.terms]
        scores = self.base.copy()
        for target, left, right, features, thresholds in self.trees:
            i = 0
            while left[i] != -1:
                i = left[i] if values[features[i]] < thresholds[i] else right[i]
            scores[target] += np.float32(thresholds[i])
        weights = np.exp(scores - scores.max())
        return weights / weights.sum(dtype=np.float64)

    def search(self, terms, candidates, key):
        query = np.mean([self.vectors[t] for t in terms], axis=0)
        similarities = self.docs @ (query / np.linalg.norm(query))
        allowed = {key(label) for label in candidates}
        return [dict(self.records[i], distance=float(1 - similarities[i]))
                for i in np.argsort(-similarities) if key(self.records[i]["disease"]) in allowed]


@lru_cache(maxsize=1)
def index():
    return Index(PORTABLE_ASSETS)
