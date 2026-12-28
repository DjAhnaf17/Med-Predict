"""Section-based medical guideline ingestion into a persistent local Chroma DB.

Supports Markdown (.md), plain text (.txt), and PDF (.pdf) files placed inside
data/raw/guidelines/. Preserves section headers and attaches metadata:
disease_name, specialty, source, section, last_updated.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


from backend.ml.features import ROOT

GUIDELINES_DIR = ROOT / "data" / "raw" / "guidelines"
CHROMA_DIR = ROOT / "data" / "processed" / "chroma"
BM25_CORPUS_PATH = ROOT / "data" / "processed" / "rag_chunks.json"
COLLECTION_NAME = "med_predict_guidelines"


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse minimal YAML-style --- frontmatter --- from Markdown files."""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, parts[2].strip()


def _split_markdown_sections(body: str) -> list[tuple[str, str]]:
    """Split markdown text on ## headings while preserving section titles."""
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    buffer: list[str] = []

    for line in body.splitlines():
        match = re.match(r"^#{1,3}\s+(.*)$", line.strip())
        if match:
            content = "\n".join(buffer).strip()
            if content:
                sections.append((current_title, content))
            current_title = match.group(1).strip()
            buffer = []
        else:
            buffer.append(line)

    tail = "\n".join(buffer).strip()
    if tail:
        sections.append((current_title, tail))
    return sections


def _load_file_chunks(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    base_meta = {
        "disease_name": path.stem.replace("_", " ").replace("-", " ").title(),
        "specialty": "General Physician",
        "source": "Internal Guideline Draft",
        "last_updated": "2026-12-25",
    }

    if suffix in {".md", ".txt"}:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        fm, body = _parse_frontmatter(raw)
        meta = {**base_meta, **fm}
        sections = _split_markdown_sections(body) if suffix == ".md" else [("Overview", body.strip())]
        chunks: list[dict[str, Any]] = []
        for idx, (section, content) in enumerate(sections):
            if not content:
                continue
            chunks.append(
                {
                    "id": f"{path.stem}::{idx}",
                    "content": f"{meta['disease_name']} — {section}\n{content}",
                    "metadata": {
                        "disease_name": meta["disease_name"],
                        "aliases": meta.get("aliases", ""),
                        "specialty": meta["specialty"],
                        "source": meta["source"],
                        "last_updated": meta["last_updated"],
                        "section": section,
                        "file": path.name,
                    },
                }
            )
        return chunks

    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        chunks = []
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            chunks.append(
                {
                    "id": f"{path.stem}::p{idx + 1}",
                    "content": text,
                    "metadata": {
                        **base_meta,
                        "section": f"Page {idx + 1}",
                        "file": path.name,
                    },
                }
            )
        return chunks

    return []


def collect_chunks(guidelines_dir: Path = GUIDELINES_DIR) -> list[dict[str, Any]]:
    if not guidelines_dir.exists():
        return []
    chunks: list[dict[str, Any]] = []
    for path in sorted(guidelines_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt", ".pdf"}:
            chunks.extend(_load_file_chunks(path))
    return chunks


def ingest_guidelines(
    guidelines_dir: Path = GUIDELINES_DIR,
    chroma_dir: Path = CHROMA_DIR,
    corpus_path: Path = BM25_CORPUS_PATH,
) -> dict[str, Any]:
    """Chunk guideline docs and persist both Chroma vector DB and BM25 JSON corpus."""
    chunks = collect_chunks(guidelines_dir)
    if not chunks:
        raise FileNotFoundError(
            f"No .md, .txt, or .pdf guideline files found in {guidelines_dir}"
        )

    chroma_dir.mkdir(parents=True, exist_ok=True)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)

    # Save BM25 corpus snapshot for hybrid keyword search
    corpus_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")

    # Try rebuilding persistent Chroma collection (requires ONNX model cached or network)
    dense_indexed = False
    chroma_note: str | None = None
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(chroma_dir))
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["content"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )
        dense_indexed = True
    except Exception as exc:
        chroma_note = f"Chroma dense indexing skipped ({type(exc).__name__}); BM25 index is active."

    return {
        "chunks_indexed": len(chunks),
        "dense_indexed": dense_indexed,
        "note": chroma_note,
        "chroma_dir": str(chroma_dir),
        "corpus_path": str(corpus_path),
        "collection": COLLECTION_NAME,
    }


if __name__ == "__main__":
    summary = ingest_guidelines()
    print(f"Indexed {summary['chunks_indexed']} chunks (BM25 ready, dense={summary['dense_indexed']})")
    if summary.get("note"):
        print(summary["note"])
