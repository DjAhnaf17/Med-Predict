"""Hybrid medical guideline retriever (Chroma dense vector + BM25 + RRF fusion)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from .ingest import BM25_CORPUS_PATH, CHROMA_DIR, COLLECTION_NAME


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


@lru_cache(maxsize=4)
def _load_bm25_index(corpus_path_str: str) -> tuple[list[dict[str, Any]], Optional[BM25Okapi]]:
    path = Path(corpus_path_str)
    if not path.exists():
        return [], None
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not chunks:
        return [], None
    tokenized = [_tokenize(c["content"]) for c in chunks]
    return chunks, BM25Okapi(tokenized)


def retrieve_guidelines(
    query: str,
    top_k: int = 5,
    disease_filter: Optional[str] = None,
    chroma_dir: Path = CHROMA_DIR,
    corpus_path: Path = BM25_CORPUS_PATH,
) -> list[dict[str, Any]]:
    """Run hybrid dense + BM25 retrieval using Reciprocal Rank Fusion (RRF)."""
    if not query or not query.strip():
        return []

    chunks, bm25 = _load_bm25_index(str(corpus_path))
    if not chunks:
        return []

    by_id: dict[str, dict[str, Any]] = {c["id"]: c for c in chunks}
    rrf_scores: dict[str, float] = {}
    rrf_k = 60.0

    # 1. BM25 lexical ranking (exact medical terms)
    if bm25 is not None:
        scores = bm25.get_scores(_tokenize(query))
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        rank = 0
        for idx in ranked_idx:
            chunk = chunks[idx]
            if disease_filter:
                dn = str(chunk["metadata"].get("disease_name", "")).casefold()
                if disease_filter.casefold() not in dn:
                    continue
            if scores[idx] <= 0:
                continue
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
            rank += 1
            if rank >= max(top_k * 3, 12):
                break

    # 2. Dense vector ranking from Chroma (only when local ONNX model is ready, so requests never block)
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
            import chromadb
            client = chromadb.PersistentClient(path=str(chroma_dir))
            collection = client.get_collection(COLLECTION_NAME)
            if collection.count() > 0:
                query_kwargs: dict[str, Any] = {
                    "query_texts": [query],
                    "n_results": min(max(top_k * 3, 12), len(chunks)),
                }
                if disease_filter:
                    query_kwargs["where"] = {"disease_name": disease_filter}
                res = collection.query(**query_kwargs)
                ids = (res.get("ids") or [[]])[0]
                for rank, cid in enumerate(ids):
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        except Exception:
            # Gracefully use BM25 scores when dense index is unavailable
            pass

    if not rrf_scores:
        return []

    top_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    results: list[dict[str, Any]] = []
    for cid in top_ids:
        item = by_id.get(cid)
        if not item:
            continue
        results.append(
            {
                "id": cid,
                "content": item["content"],
                "source": item["metadata"].get("source", "Medical Guideline"),
                "score": round(rrf_scores[cid], 6),
                "metadata": item["metadata"],
            }
        )
    return results
