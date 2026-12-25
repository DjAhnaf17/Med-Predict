import joblib

from backend.ml.features import MODEL_PATH
from backend.rag.ingest import collect_chunks
from backend.rag.retriever import retrieve_guidelines
from backend.tools.specialist_directory import (
    DISEASE_TO_SPECIALTY_KEY,
    get_recommended_doctors,
    list_all_specialists,
)


def test_guidelines_collect_with_metadata():
    chunks = collect_chunks()
    assert len(chunks) >= 12
    sample = chunks[0]
    assert "content" in sample and sample["content"].strip()
    meta = sample["metadata"]
    assert meta.get("disease_name")
    assert meta.get("specialty")
    assert meta.get("source")
    assert meta.get("last_updated")


def test_rag_retriever_returns_relevant_chunks():
    results = retrieve_guidelines("migraine headache dark room triggers", top_k=3)
    assert len(results) >= 1
    assert any("migraine" in r["content"].lower() for r in results)
    assert all(r.get("source") for r in results)


def test_all_model_diseases_mapped_to_specialist():
    bundle = joblib.load(MODEL_PATH)
    labels = [str(x) for x in bundle["label_encoder"].classes_]
    for disease in labels:
        norm = " ".join(disease.strip().casefold().split())
        assert norm in DISEASE_TO_SPECIALTY_KEY, f"Missing mapping for: {disease}"


def test_specialist_directory_demo_flags():
    docs = list_all_specialists()
    assert len(docs) == 11
    for doc in docs:
        assert doc["is_demo"] is True
        assert doc["map_url"].startswith("https://www.google.com/maps/search/")
        assert "Chennai" in doc["area"]
    recs = get_recommended_doctors(["Migraine", "GERD"], limit=2)
    assert len(recs) == 2
    assert recs[0]["specialty"] == "Neurologist"
