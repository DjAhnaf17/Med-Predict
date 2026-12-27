"""Build the Vercel runtime assets locally. Only public reference text enters MedGemma."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from backend.config import MEDGEMMA_MODEL_ID
from backend.ml.features import MODEL_PATH
from backend.rag.disease_index import disease_id, records
from backend.rag.embeddings import embed
from backend.rag.pipeline import checked_excerpt


def build(out):
    bundle = joblib.load(MODEL_PATH)
    docs = list(records())
    labels = bundle["label_encoder"].classes_.tolist()
    terms = bundle["symptom_encoder"].classes_.tolist()
    if bundle["synthetic"] or set(map(disease_id, labels)) != {disease_id(d["disease"]) for d in docs}:
        raise ValueError("Train on the matching reference data first")
    texts = [f"{d['disease']}. Symptoms: {', '.join(d['symptom_weights'])}. {d['description']}" for d in docs]
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / "vectors.npz", terms=embed(terms), docs=embed(texts))
    booster = bundle["model"].get_booster()
    learner = json.loads(booster.save_raw(raw_format="json"))["learner"]
    if learner["objective"]["name"] != "multi:softprob" or learner["gradient_booster"]["name"] != "gbtree":
        raise ValueError("Expected multiclass tree classifier")
    model = learner["gradient_booster"]["model"]
    trees = []
    for target, tree in zip(model["tree_info"], model["trees"], strict=True):
        if any(tree["split_type"]):
            raise ValueError("Expected numeric splits")
        trees.append([target, tree["left_children"], tree["right_children"],
                      tree["split_indices"], tree["split_conditions"]])
    base = json.loads(learner["learner_model_param"]["base_score"])
    (out / "trees.json").write_text(json.dumps(dict(trees=trees, base=base, labels=labels, terms=terms)))
    references = []
    for doc in docs:
        choice = checked_excerpt(doc)
        references.append({k: doc[k] for k in ("source", "description", "disease")} | {"choice": choice})
    (out / "references.json").write_text(json.dumps({"model": MEDGEMMA_MODEL_ID, "records": references}))
    print(len(terms), "terms,", len(labels), "labels,", sum(bool(r["choice"]) for r in references), "excerpts")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
