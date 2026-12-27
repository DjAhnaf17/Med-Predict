"""CSV disease references for symptom chat, independent of guideline search."""
import csv
import json
from collections import defaultdict
from functools import lru_cache


from backend.ml.features import ROOT, normalize


DB = ROOT / "data/chroma_db"
NAME = "diseases_minilm_v1"


def disease_id(label):
    return normalize(label).replace("hemmorhoids", "hemorrhoids")


@lru_cache
def client(path):
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src)
        next(reader)
        for row in reader:
            if row:
                yield [value.strip() for value in row]


def records(data=ROOT / "data"):
    ref = data / "reference"
    descriptions = {disease_id(d): (d, text) for d, text in rows(ref / "symptom_Description.csv")}
    precautions = {disease_id(d): [p for p in items if p]
                   for d, *items in rows(ref / "symptom_precaution.csv")}
    weights = {}
    for symptom, value in rows(ref / "Symptom-severity.csv"):
        key = normalize(symptom).replace("ofurine", "of urine")
        if key != "prognosis":
            weights[key] = int(value)
    groups = defaultdict(set)
    for disease, *items in rows(data / "raw/dataset.csv"):
        groups[disease_id(disease)].update(normalize(s) for s in items if s)
    if not groups or groups.keys() != descriptions.keys() or groups.keys() != precautions.keys():
        raise ValueError("Disease labels do not match across the CSV files")
    for key, symptoms in groups.items():
        label, text = descriptions[key]
        yield {"disease": label, "description": text, "precautions": precautions[key],
               "symptom_weights": {s: weights[s] for s in sorted(symptoms)},
               "source": f"symptom_Description.csv#{label}"}


def ingest(data=ROOT / "data", path=DB):
    docs = list(records(data))
    texts = [f"{d['disease']}. Symptoms: {', '.join(d['symptom_weights'])}. {d['description']}"
             for d in docs]
    from .embeddings import embed
    vectors = embed(texts)
    collection = client(path).get_or_create_collection(
        NAME, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
    ids = [disease_id(d["disease"]) for d in docs]
    collection.upsert(ids=ids, documents=texts, embeddings=vectors,
                      metadatas=[{"key": key, "record": json.dumps(d)} for key, d in zip(ids, docs)])
    stale = set(collection.get(include=[])["ids"]) - set(ids)
    if stale:
        collection.delete(ids=list(stale))
    return collection.count()


def retrieve(query: str, top_k: int = 5, *, candidates=None, path=DB):
    if not query.strip() or type(top_k) is not int or top_k < 1:
        raise ValueError("Provide a query and positive top_k")
    collection = client(path).get_collection(NAME, embedding_function=None)
    options = {}
    limit = collection.count()
    if candidates is not None:
        ids = sorted({disease_id(d) for d in candidates})
        if not ids:
            return []
        options["where"] = {"key": {"$in": ids}}
        limit = min(limit, len(ids))
    exact = disease_id(query)
    from .embeddings import embed
    result = collection.query(query_embeddings=embed([query]), n_results=limit, **options)
    hits = [dict(json.loads(meta["record"]), distance=float(distance))
            for meta, distance in zip(result["metadatas"][0], result["distances"][0])]
    return sorted(hits, key=lambda r: disease_id(r["disease"]) != exact)[:top_k]


if __name__ == "__main__":
    print(f"Indexed {ingest()} disease records.")
