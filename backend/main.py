"""FastAPI backend for Med-Predict."""

from functools import lru_cache
from typing import Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.ml.features import MODEL_PATH, normalize
from backend.ml.ml_tool import predict_disease_ml
from backend.tools.red_flag_checker import check_red_flags

DISCLAIMER = (
    "For informational use only. These results are not a medical diagnosis or "
    "prescription. Always consult a licensed healthcare professional."
)

app = FastAPI(title="Med-Predict API", version="0.2.0")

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
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run python backend/ml/train_model.py first."
        )
    return joblib.load(MODEL_PATH)


class PredictRequest(BaseModel):
    symptoms: list[str] = Field(..., min_length=1, description="Selected symptom tokens")
    top_k: int = Field(default=5, ge=1, le=10)
    notes: str = Field(default="", max_length=1000)
    severity: Literal["routine", "mild", "moderate", "urgent"] = "mild"


class DiseasePrediction(BaseModel):
    disease: str
    probability: float


class PredictResponse(BaseModel):
    predictions: list[DiseasePrediction]
    recognized_symptoms: list[str]
    unrecognized_symptoms: list[str]
    is_emergency: bool
    emergency_reason: Optional[str] = None
    disclaimer: str
    synthetic_model: bool


@app.get("/health")
def health():
    try:
        bundle = load_model_bundle()
        return {
            "status": "ok",
            "model_loaded": True,
            "symptom_count": int(len(bundle["symptom_encoder"].classes_)),
            "disease_count": int(len(bundle["label_encoder"].classes_)),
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

    symptoms = sorted(str(s) for s in bundle["symptom_encoder"].classes_)
    return {"symptoms": symptoms}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    is_emergency, emergency_reason = check_red_flags(
        payload.symptoms, payload.notes
    )

    try:
        bundle = load_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    known_vocab = {str(s) for s in bundle["symptom_encoder"].classes_}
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

    # If emergency red-flag detected, return immediate warning without normal prediction
    if is_emergency:
        return PredictResponse(
            predictions=[],
            recognized_symptoms=recognized,
            unrecognized_symptoms=unrecognized,
            is_emergency=True,
            emergency_reason=emergency_reason,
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

    ranked = predict_disease_ml(recognized, top_k=payload.top_k)

    return PredictResponse(
        predictions=[DiseasePrediction(**item) for item in ranked],
        recognized_symptoms=recognized,
        unrecognized_symptoms=unrecognized,
        is_emergency=False,
        emergency_reason=None,
        disclaimer=DISCLAIMER,
        synthetic_model=bool(bundle.get("synthetic", False)),
    )
