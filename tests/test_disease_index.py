import pytest

from backend.rag import pipeline
from backend.rag.disease_index import DB, ingest, records, retrieve


@pytest.mark.parametrize("answer", ["0", "3", "1 and more", ""])
def test_invalid_selection(monkeypatch, answer):
    monkeypatch.setattr(pipeline, "generate_text", lambda prompt, **kwargs: answer)
    assert pipeline.checked_excerpt({"description": "First. Second.", "disease": "X"}) is None


def test_verbatim(monkeypatch):
    monkeypatch.setattr(pipeline, "generate_text", lambda prompt, **kwargs: "2")
    record = {"description": "First. Second.", "source": "sample", "disease": "X"}
    assert pipeline.checked_excerpt(record) == {"excerpt": "Second.", "source": "sample"}


@pytest.mark.skipif(not DB.exists(), reason="Build local CSV index first")
def test_local_index(tmp_path):
    docs = list(records())
    assert len(docs) == 41
    assert len({s for d in docs for s in d["symptom_weights"]}) == 131
    assert ingest(path=tmp_path) == ingest(path=tmp_path) == 41
    for doc in docs:
        assert retrieve(doc["disease"], 1, path=tmp_path)[0]["source"] == doc["source"]
    query = "itching skin rash nodal skin eruptions"
    assert retrieve(query, 1, path=tmp_path)[0]["disease"] == "Fungal infection"
    assert retrieve(query, candidates=["Migraine"], path=tmp_path)[0]["disease"] == "Migraine"
    with pytest.raises(ValueError, match="Unrecognized"):
        pipeline.analyze(["itching", "unknown"])
