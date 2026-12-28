"""Hybrid medical guideline retriever (BM25 + synonym expansion + Chroma + RRF + confidence)."""

from __future__ import annotations

import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from backend.ml.features import ROOT
from .ingest import BM25_CORPUS_PATH, CHROMA_DIR, COLLECTION_NAME
from .synonyms import expand_query, normalize_text

DATASET_PATH = ROOT / "data" / "raw" / "dataset.csv"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(text))


def _chunk_search_text(chunk: dict[str, Any]) -> str:
    meta = chunk.get("metadata") or {}
    disease = str(meta.get("disease_name", ""))
    aliases = str(meta.get("aliases", ""))
    section = str(meta.get("section", ""))
    specialty = str(meta.get("specialty", ""))
    content = str(chunk.get("content", ""))
    # Boost disease title & aliases so exact/synonym lookups rank reliably high.
    return f"{disease} {disease} {aliases} {aliases} {specialty} {section} {content}"


@lru_cache(maxsize=2)
def _get_chroma_collection(chroma_dir_str: str):
    import chromadb
    client = chromadb.PersistentClient(path=chroma_dir_str)
    return client.get_collection(COLLECTION_NAME)


@lru_cache(maxsize=4)
def _load_bm25_index(
    corpus_path_str: str,
    mtime_ns: int = 0,
) -> tuple[list[dict[str, Any]], Optional[BM25Okapi]]:
    _ = mtime_ns
    path = Path(corpus_path_str)
    if not path.exists():
        return [], None
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not chunks:
        return [], None
    tokenized = [_tokenize(_chunk_search_text(c)) for c in chunks]
    return chunks, BM25Okapi(tokenized)


def _score_to_evidence(top_norm: float) -> str:
    if top_norm >= 72:
        return "strong"
    if top_norm >= 42:
        return "moderate"
    return "limited"


def retrieve_guidelines_with_meta(
    query: str,
    top_k: int = 5,
    disease_filter: Optional[str] = None,
    chroma_dir: Path = CHROMA_DIR,
    corpus_path: Path = BM25_CORPUS_PATH,
) -> dict[str, Any]:
    """Run hybrid retrieval returning ranked chunks with citation IDs & evidence confidence."""
    if not query or not query.strip():
        return {"results": [], "expanded_terms": [], "evidence_level": "limited"}

    if not corpus_path.exists():
        return {"results": [], "expanded_terms": [], "evidence_level": "limited"}

    mtime_ns = corpus_path.stat().st_mtime_ns
    chunks, bm25 = _load_bm25_index(str(corpus_path), mtime_ns)
    if not chunks:
        return {"results": [], "expanded_terms": [], "evidence_level": "limited"}

    expanded_query, expanded_terms = expand_query(query)
    orig_tokens = _tokenize(query)
    exp_tokens = _tokenize(expanded_query)

    by_id: dict[str, dict[str, Any]] = {c["id"]: c for c in chunks}
    rrf_scores: dict[str, float] = {}
    bm25_raw: dict[str, float] = {}
    rrf_k = 60.0

    # 1. Weighted BM25 lexical + synonym ranking
    if bm25 is not None and exp_tokens:
        raw_exp = bm25.get_scores(exp_tokens)
        raw_orig = bm25.get_scores(orig_tokens) if orig_tokens else raw_exp
        blended = [float(raw_orig[i]) * 1.35 + float(raw_exp[i]) * 0.65 for i in range(len(chunks))]
        ranked_idx = sorted(range(len(blended)), key=lambda i: blended[i], reverse=True)
        rank = 0
        for idx in ranked_idx:
            chunk = chunks[idx]
            if disease_filter:
                meta = chunk.get("metadata") or {}
                dn = normalize_text(f"{meta.get('disease_name', '')} {meta.get('aliases', '')}")
                if normalize_text(disease_filter) not in dn:
                    continue
            score = blended[idx]
            if score <= 0:
                continue
            cid = chunk["id"]
            bm25_raw[cid] = score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
            rank += 1
            if rank >= max(top_k * 3, 15):
                break

    # 2. Optional dense vector ranking from Chroma when local ONNX model is ready
    onnx_ready = (
        Path.home()
        / ".cache"
        / "chroma"
        / "onnx_models"
        / "all-MiniLM-L6-v2"
        / "onnx"
        / "model.onnx"
    ).exists()
    if chroma_dir.exists() and onnx_ready:
        try:
            collection = _get_chroma_collection(str(chroma_dir))
            if collection.count() > 0:
                query_kwargs: dict[str, Any] = {
                    "query_texts": [expanded_query],
                    "n_results": min(max(top_k * 3, 15), len(chunks)),
                }
                if disease_filter:
                    query_kwargs["where"] = {"disease_name": disease_filter}
                res = collection.query(**query_kwargs)
                ids = (res.get("ids") or [[]])[0]
                for rank, cid in enumerate(ids):
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        except Exception:
            pass

    if not rrf_scores:
        return {"results": [], "expanded_terms": expanded_terms, "evidence_level": "limited"}

    # Sort primarily by RRF fusion, breaking ties with raw BM25 relevance
    top_ids = sorted(
        rrf_scores,
        key=lambda cid: (rrf_scores[cid], bm25_raw.get(cid, 0.0)),
        reverse=True,
    )[:top_k]

    max_bm25 = max((bm25_raw.get(cid, 0.0) for cid in top_ids), default=0.0)
    top_raw_rrf = rrf_scores.get(top_ids[0], 0.0)
    results: list[dict[str, Any]] = []
    for idx, cid in enumerate(top_ids, start=1):
        item = by_id.get(cid)
        if not item:
            continue
        meta = item.get("metadata") or {}
        rel_bm25 = (bm25_raw.get(cid, 0.0) / max_bm25) if max_bm25 > 0 else 0.5
        rel_rrf = (rrf_scores[cid] / top_raw_rrf) if top_raw_rrf > 0 else 0.5
        # Scale top-hit strength thoughtfully using absolute BM25 signal + relative rank
        strength_boost = min(1.0, bm25_raw.get(cid, 0.0) / 14.0) if max_bm25 > 0 else 0.45
        confidence = int(round(min(98, max(22, (0.45 * strength_boost + 0.3 * rel_bm25 + 0.25 * rel_rrf) * 100))))
        results.append(
            {
                "id": cid,
                "citation_id": idx,
                "content": item["content"],
                "source": meta.get("source", "Medical Guideline"),
                "score": round(rrf_scores[cid], 6),
                "confidence": confidence,
                "evidence_level": _score_to_evidence(confidence),
                "metadata": meta,
            }
        )

    evidence_level = results[0]["evidence_level"] if results else "limited"
    return {
        "results": results,
        "expanded_terms": expanded_terms,
        "evidence_level": evidence_level,
    }


def retrieve_guidelines(
    query: str,
    top_k: int = 5,
    disease_filter: Optional[str] = None,
    chroma_dir: Path = CHROMA_DIR,
    corpus_path: Path = BM25_CORPUS_PATH,
) -> list[dict[str, Any]]:
    """Backwards-compatible wrapper returning ranked guideline chunks with citation fields."""
    return retrieve_guidelines_with_meta(
        query=query,
        top_k=top_k,
        disease_filter=disease_filter,
        chroma_dir=chroma_dir,
        corpus_path=corpus_path,
    )["results"]


def get_rag_coverage(
    corpus_path: Path = BM25_CORPUS_PATH,
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """Report guideline coverage across all diseases present in dataset.csv."""
    if not corpus_path.exists():
        return {
            "total_diseases": 0,
            "covered_diseases": 0,
            "coverage_pct": 0.0,
            "total_chunks": 0,
            "missing_diseases": [],
        }

    chunks = json.loads(corpus_path.read_text(encoding="utf-8"))
    indexed_labels: set[str] = set()
    for c in chunks:
        meta = c.get("metadata") or {}
        dn = normalize_text(str(meta.get("disease_name", "")))
        if dn:
            indexed_labels.add(dn)
        for alias in str(meta.get("aliases", "")).split(","):
            al = normalize_text(alias)
            if al:
                indexed_labels.add(al)

    if not dataset_path.exists():
        return {
            "total_diseases": len({(c.get("metadata") or {}).get("disease_name", "") for c in chunks} - {""}),
            "covered_diseases": len({(c.get("metadata") or {}).get("disease_name", "") for c in chunks} - {""}),
            "coverage_pct": 100.0 if chunks else 0.0,
            "total_chunks": len(chunks),
            "missing_diseases": [],
        }

    with dataset_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    diseases = sorted({r[0].strip() for r in rows[1:] if r and r[0].strip()})
    missing = [d for d in diseases if normalize_text(d) not in indexed_labels]
    covered = len(diseases) - len(missing)
    return {
        "total_diseases": len(diseases),
        "covered_diseases": covered,
        "coverage_pct": round((covered / len(diseases)) * 100, 1) if diseases else 0.0,
        "total_chunks": len(chunks),
        "missing_diseases": missing,
    }
