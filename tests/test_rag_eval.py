"""RAG coverage, synonym-expansion, and retrieval quality benchmark harness."""

from __future__ import annotations

import csv
from pathlib import Path

from backend.rag.retriever import (
    DATASET_PATH,
    get_rag_coverage,
    retrieve_guidelines_with_meta,
)
from backend.rag.synonyms import expand_query, normalize_text


def _load_dataset_diseases() -> list[str]:
    with Path(DATASET_PATH).open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return sorted({r[0].strip() for r in rows[1:] if r and r[0].strip()})


def test_rag_covers_all_41_diseases() -> None:
    cov = get_rag_coverage()
    assert cov["total_diseases"] == 41
    assert cov["covered_diseases"] == 41, f"Missing: {cov['missing_diseases']}"
    assert cov["coverage_pct"] == 100.0
    assert cov["total_chunks"] >= 164


def test_all_41_disease_queries_hit_recall_at_3() -> None:
    diseases = _load_dataset_diseases()
    hits_at_1 = 0
    hits_at_3 = 0
    rr_sum = 0.0

    for disease in diseases:
        target = normalize_text(disease)
        out = retrieve_guidelines_with_meta(disease, top_k=3)
        results = out["results"]
        assert len(results) >= 1, f"No results for {disease}"

        matched_rank = None
        for idx, r in enumerate(results, start=1):
            meta = r["metadata"]
            cand = normalize_text(
                f"{meta.get('disease_name', '')} {meta.get('aliases', '')}"
            )
            if target in cand or any(
                part and part in cand for part in target.split() if len(part) >= 5
            ):
                matched_rank = idx
                break

        if matched_rank is not None:
            hits_at_3 += 1
            rr_sum += 1.0 / matched_rank
            if matched_rank == 1:
                hits_at_1 += 1

    recall_at_3 = hits_at_3 / len(diseases)
    mrr = rr_sum / len(diseases)
    assert recall_at_3 >= 0.95, f"Recall@3 too low: {recall_at_3:.3f} (top1={hits_at_1}/{len(diseases)})"
    assert mrr >= 0.85, f"MRR too low: {mrr:.3f}"


def test_layperson_synonym_expansion_and_retrieval() -> None:
    cases = [
        ("burning chest after eating", "gerd"),
        ("room spinning when I turn in bed", "vertigo"),
        ("yellow eyes and dark urine", "jaundice"),
        ("burning urination painful pee", "urinary tract infection"),
        ("mosquito fever low platelets", "dengue"),
        ("red itchy ring on skin", "fungal infection"),
        ("bulging leg veins aching", "varicose veins"),
        ("loose motion stomach flu", "gastroenteritis"),
        ("shivering fever chills sweating", "malaria"),
        ("low sugar shakiness dizzy", "hypoglycemia"),
        ("peptic ulcer diseae", "peptic ulcer"),
        ("osteoarthristis knee wear", "osteoarthritis"),
        ("honey crusted sores skin", "impetigo"),
        ("chest pressure left arm pain", "heart attack"),
        ("silvery scales elbows plaque", "psoriasis"),
    ]
    hits = 0
    for query, expected in cases:
        expanded, _ = expand_query(query)
        assert expanded
        out = retrieve_guidelines_with_meta(query, top_k=3)
        assert out["results"], f"Empty RAG results for: {query}"
        assert out["evidence_level"] in {"strong", "moderate", "limited"}
        found = any(
            expected in normalize_text(
                f"{r['metadata'].get('disease_name', '')} {r['metadata'].get('aliases', '')}"
            )
            for r in out["results"]
        )
        if found:
            hits += 1
        # Validate citation & confidence bounds
        for idx, r in enumerate(out["results"], start=1):
            assert r["citation_id"] == idx
            assert 0 <= r["confidence"] <= 100

    assert hits >= 14, f"Layperson synonym Recall@3 too low: {hits}/{len(cases)}"
