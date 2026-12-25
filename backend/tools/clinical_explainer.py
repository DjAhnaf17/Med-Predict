"""RAG-grounded clinical explanation & doctor questions helper.

Uses local 4-bit MLX MedGemma 1.5 4B when prepared under models/medgemma-mlx-4bit/.
Falls back cleanly to a deterministic summary derived ONLY from retrieved RAG
guideline chunks so the endpoint stays fast, grounded, and offline-safe.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.ml.features import ROOT

MLX_MODEL_DIR = ROOT / "models" / "medgemma-mlx-4bit"


def _deterministic_summary(
    top_condition: str,
    symptoms: list[str],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    doctor_questions: list[str] = []
    home_care: list[str] = []
    overview = ""

    for ch in chunks:
        section = str((ch.get("metadata") or {}).get("section", "")).lower()
        body = str(ch.get("content", ""))
        lines = [ln.strip().lstrip("-• ").strip() for ln in body.splitlines() if ln.strip()]
        # Skip heading line ("Disease — Section")
        if len(lines) > 1 and "—" in lines[0]:
            lines = lines[1:]

        if "question" in section:
            for ln in lines:
                if ln.endswith("?") and ln not in doctor_questions:
                    doctor_questions.append(ln)
        elif "home care" in section or "care" in section:
            for ln in lines:
                if ln not in home_care:
                    home_care.append(ln)
        elif "overview" in section and not overview and lines:
            overview = lines[0]

    if not doctor_questions:
        sym_text = ", ".join(symptoms[:3]) if symptoms else "these symptoms"
        doctor_questions = [
            f"Could my symptoms ({sym_text}) be related to {top_condition} or another condition?",
            "What tests or follow-up visits should I consider next?",
            "Which warning signs should prompt me to seek urgent care?",
        ]

    if not home_care:
        home_care = [
            "Rest well, stay hydrated, and note any changes in symptom severity.",
            "Keep a simple timeline of when symptoms started to share with your doctor.",
        ]

    explanation = overview or (
        f"Based on your selected symptoms ({', '.join(symptoms[:4])}), "
        f"{top_condition} appeared as the top statistical match. "
        "This is not a medical diagnosis—please review these results with a qualified doctor."
    )

    return {
        "engine": "rag_template",
        "explanation": explanation,
        "home_care": home_care[:4],
        "doctor_questions": doctor_questions[:4],
    }


def generate_clinical_summary(
    top_condition: str,
    symptoms: list[str],
    chunks: list[dict[str, Any]],
    use_medgemma: bool = False,
) -> dict[str, Any]:
    """Return a grounded explanation, home care tips, and doctor questions."""
    if use_medgemma and (MLX_MODEL_DIR / "config.json").exists():
        try:
            from backend.ml.medgemma import generate_text  # type: ignore

            context = "\n\n".join(c["content"] for c in chunks[:3])[:1800]
            prompt = (
                "You are a cautious medical education assistant. Using ONLY the "
                "reference text below, write 2 short sentences explaining the top "
                "possible condition without prescribing drugs or dosages.\n\n"
                f"Top possible condition: {top_condition}\n"
                f"Symptoms: {', '.join(symptoms)}\n"
                f"Reference:\n{context}\n\nExplanation:"
            )
            text = str(generate_text(prompt)).strip()
            if text:
                base = _deterministic_summary(top_condition, symptoms, chunks)
                base["engine"] = "medgemma_mlx"
                base["explanation"] = text
                return base
        except Exception:
            pass

    return _deterministic_summary(top_condition, symptoms, chunks)
