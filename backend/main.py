"""FastAPI backend for Med-Predict."""

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Literal, Optional

import joblib
from backend.config import PORTABLE_ASSETS
from backend.portable import index

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.graph.api import router as agent_router
from backend.ml.confidence import assess_prediction_confidence
from backend.ml.features import MODEL_PATH, normalize
from backend.ml.ml_tool import _load_cached_bundle, predict_disease_ml
from backend.ml.reranker import get_disease_profiles, rerank_with_symptom_overlap
from backend.rag.ingest import BM25_CORPUS_PATH
from backend.rag.retriever import (
    _load_bm25_index,
    get_rag_coverage,
    retrieve_guidelines,
    retrieve_guidelines_with_meta,
)
from backend.tools.clinical_explainer import generate_clinical_summary
from backend.tools.red_flag_checker import check_red_flags
from backend.tools.specialist_directory import (
    DEMO_DISCLAIMER,
    get_recommended_doctors,
    list_all_specialists,
)

DISCLAIMER = (
    "For informational use only. These results are not a medical diagnosis or "
    "prescription. Always consult a licensed healthcare professional."
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-warm lightweight in-memory caches so the first /predict is instant."""
    try:
        load_model_bundle()
        if not PORTABLE_ASSETS and MODEL_PATH.exists():
            _load_cached_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
        get_disease_profiles()
        if BM25_CORPUS_PATH.exists():
            _load_bm25_index(str(BM25_CORPUS_PATH), BM25_CORPUS_PATH.stat().st_mtime_ns)
    except Exception:
        # Never block server startup if optional warm-up assets are absent.
        pass
    yield


app = FastAPI(title="Med-Predict API", version="0.3.0", lifespan=lifespan)
app.include_router(agent_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def load_model_bundle() -> dict:
    if PORTABLE_ASSETS:
        model = index()
        return dict(terms=model.terms, labels=model.labels, synthetic=False)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run python backend/ml/train_model.py first."
        )
    bundle = joblib.load(MODEL_PATH)
    return dict(terms=bundle["symptom_encoder"].classes_, labels=bundle["label_encoder"].classes_,
                synthetic=bundle["synthetic"])


class PredictRequest(BaseModel):
    symptoms: list[str] = Field(..., min_length=1, description="Selected symptom tokens")
    top_k: int = Field(default=5, ge=1, le=10)
    notes: str = Field(default="", max_length=1000)
    severity: Literal["routine", "mild", "moderate", "urgent"] = "mild"
    use_medgemma: bool = False


class DiseasePrediction(BaseModel):
    disease: str
    probability: float


class PredictResponse(BaseModel):
    predictions: list[DiseasePrediction]
    recognized_symptoms: list[str]
    unrecognized_symptoms: list[str]
    is_emergency: bool
    emergency_reason: Optional[str] = None
    recommended_doctors: list[dict[str, Any]] = Field(default_factory=list)
    guideline_chunks: list[dict[str, Any]] = Field(default_factory=list)
    clinical_summary: Optional[dict[str, Any]] = None
    confidence_tier: Optional[Literal["high", "moderate", "low"]] = None
    confidence_note: Optional[str] = None
    follow_up_questions: list[str] = Field(default_factory=list)
    demo_doctors_notice: str = DEMO_DISCLAIMER
    disclaimer: str
    synthetic_model: bool


@app.get("/health")
def health():
    try:
        bundle = load_model_bundle()
        return {
            "status": "ok",
            "model_loaded": True,
            **({"medgemma": index().model, "mode": "cached_excerpts",
                "references": len(index().records),
                "excerpts": sum(bool(r["choice"]) for r in index().records)} if PORTABLE_ASSETS else {}),
            "symptom_count": int(len(bundle["terms"])),
            "disease_count": int(len(bundle["labels"])),
            "synthetic_model": bool(bundle.get("synthetic", False)),
        }
    except FileNotFoundError as exc:
        return {
            "status": "degraded",
            "model_loaded": False,
            "detail": str(exc),
        }


@app.get("/symptoms")
def list_symptoms():
    try:
        bundle = load_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    symptoms = sorted(str(s) for s in bundle["terms"])
    return {"symptoms": symptoms}


@app.get("/doctors")
def list_doctors(disease: Optional[str] = Query(default=None)):
    """Return demo Chennai specialists (optionally ranked for a specific disease)."""
    if disease:
        return {
            "doctors": get_recommended_doctors([disease], limit=3),
            "notice": DEMO_DISCLAIMER,
        }
    return {
        "doctors": list_all_specialists(),
        "notice": DEMO_DISCLAIMER,
    }


@app.get("/rag/search")
def rag_search(q: str = Query(..., min_length=2), top_k: int = Query(default=5, ge=1, le=10)):
    """Direct synonym-expanded hybrid RAG search over ingested medical guidelines."""
    payload = retrieve_guidelines_with_meta(q, top_k=top_k)
    return {"query": q, **payload}


@app.get("/rag/coverage")
def rag_coverage():
    """Report guideline coverage across all trained dataset diseases."""
    return get_rag_coverage()


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    is_emergency, emergency_reason = check_red_flags(
        payload.symptoms, payload.notes
    )

    try:
        bundle = load_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    known_vocab = {str(s) for s in bundle["terms"]}
    recognized: list[str] = []
    unrecognized: list[str] = []

    for raw in payload.symptoms:
        token = normalize(raw)
        if not token:
            continue
        if token in known_vocab:
            if token not in recognized:
                recognized.append(token)
        else:
            if raw.strip() not in unrecognized:
                unrecognized.append(raw.strip())

    # If emergency red-flag detected, return immediate warning + cardiology/ER specialist
    if is_emergency:
        return PredictResponse(
            predictions=[],
            recognized_symptoms=recognized,
            unrecognized_symptoms=unrecognized,
            is_emergency=True,
            emergency_reason=emergency_reason,
            recommended_doctors=get_recommended_doctors(["heart attack", "paralysis (brain hemorrhage)"], limit=2),
            guideline_chunks=[],
            disclaimer=(
                "Please seek emergency medical care immediately. Do not rely on "
                "this app during a medical emergency."
            ),
            synthetic_model=bool(bundle.get("synthetic", False)),
        )

    if not recognized:
        raise HTTPException(
            status_code=400,
            detail="None of the entered symptoms matched the model vocabulary.",
        )

    total_diseases = len(bundle["labels"])
    raw_ranked = predict_disease_ml(recognized, top_k=max(payload.top_k, min(total_diseases, 41)))
    if not bundle.get("synthetic", False):
        ranked = rerank_with_symptom_overlap(raw_ranked, recognized, top_k=payload.top_k)
    else:
        ranked = raw_ranked[:payload.top_k]

    top_diseases = [item["disease"] for item in ranked]
    confidence_tier, confidence_note, follow_up_questions = (
        assess_prediction_confidence(ranked, recognized)
    )

    doctors = get_recommended_doctors(top_diseases, limit=3)

    # Anchor RAG retrieval to the top matched condition(s) so generic words like
    # "headache" or "fever" never pull unrelated emergency guidelines (e.g. stroke).
    guidelines: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    rag_query = " ".join(top_diseases[:1] + recognized[:5])
    if top_diseases:
        for chunk in retrieve_guidelines(rag_query, top_k=4, disease_filter=top_diseases[0]):
            cid = str(chunk.get("id", ""))
            if cid and cid not in seen_chunk_ids:
                seen_chunk_ids.add(cid)
                guidelines.append(chunk)
    if len(guidelines) < 4 and len(top_diseases) > 1:
        secondary_query = " ".join(top_diseases[1:2] + recognized[:4])
        for chunk in retrieve_guidelines(
            secondary_query,
            top_k=4 - len(guidelines),
            disease_filter=top_diseases[1],
        ):
            cid = str(chunk.get("id", ""))
            if cid and cid not in seen_chunk_ids:
                seen_chunk_ids.add(cid)
                guidelines.append(chunk)
    if not guidelines:
        guidelines = retrieve_guidelines(" ".join(top_diseases[:2] + recognized[:5]), top_k=4)
    for idx, chunk in enumerate(guidelines, start=1):
        chunk["citation_id"] = idx
    summary = generate_clinical_summary(
        top_condition=top_diseases[0] if top_diseases else "Unknown",
        symptoms=recognized,
        chunks=guidelines,
        use_medgemma=payload.use_medgemma,
    )

    return PredictResponse(
        predictions=[DiseasePrediction(**item) for item in ranked],
        recognized_symptoms=recognized,
        unrecognized_symptoms=unrecognized,
        is_emergency=False,
        emergency_reason=None,
        recommended_doctors=doctors,
        guideline_chunks=guidelines,
        clinical_summary=summary,
        confidence_tier=confidence_tier,
        confidence_note=confidence_note,
        follow_up_questions=follow_up_questions,
        disclaimer=DISCLAIMER,
        synthetic_model=bool(bundle.get("synthetic", False)),
    )
