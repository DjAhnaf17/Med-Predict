"""Honest confidence calibration metadata and adaptive follow-up questions.

Strictly non-diagnostic: helps patients understand when a match is uncertain
because too few symptoms were entered or the top two conditions overlap heavily.
"""

from __future__ import annotations

from typing import Literal

ConfidenceTier = Literal["high", "moderate", "low"]

# Key distinguishing symptoms for common conditions (normalized lowercase terms).
# Used only to suggest clarifying questions to ask before consulting a doctor.
DISTINGUISHING_SYMPTOMS: dict[str, list[str]] = {
    "dengue": ["pain behind the eyes", "joint pain", "skin rash", "high fever"],
    "malaria": ["chills", "shivering", "sweating", "high fever"],
    "typhoid": ["belly pain", "constipation", "toxic look (typhos)", "high fever"],
    "common cold": ["continuous sneezing", "runny nose", "sinus pressure", "throat irritation"],
    "allergy": ["watering from eyes", "continuous sneezing", "itching"],
    "pneumonia": ["rusty sputum", "chest pain", "fast heart rate", "phlegm"],
    "bronchial asthma": ["wheezing", "mucoid sputum", "family history", "breathlessness"],
    "tuberculosis": ["blood in sputum", "weight loss", "night sweats", "mild fever"],
    "migraine": ["visual disturbances", "acidity", "stiff neck", "headache"],
    "gerd": ["acidity", "stomach pain", "ulcers on tongue", "chest pain"],
    "gastroenteritis": ["sunken eyes", "dehydration", "diarrhoea", "vomiting"],
    "peptic ulcer diseae": ["internal itching", "indigestion", "loss of appetite", "abdominal pain"],
    "urinary tract infection": ["burning micturition", "bladder discomfort", "foul smell of urine"],
    "diabetes": ["excessive hunger", "polyuria", "increased appetite", "irregular sugar level"],
    "hypoglycemia": ["sweating", "palpitations", "anxiety", "slurred speech"],
    "hypertension": ["dizziness", "loss of balance", "lack of concentration", "chest pain"],
    "jaundice": ["yellowish skin", "dark urine", "yellowing of eyes", "weight loss"],
    "fungal infection": ["dischromic patches", "nodal skin eruptions", "skin rash", "itching"],
    "psoriasis": ["silver like dusting", "skin peeling", "inflammatory nails", "joint pain"],
    "chicken pox": ["red spots over body", "mild fever", "lethargy", "itching"],
    "impetigo": ["blister", "red sore around nose", "yellow crust ooze"],
    "hyperthyroidism": ["fast heart rate", "excessive hunger", "abnormal menstruation", "weight loss"],
    "hypothyroidism": ["weight gain", "cold hands and feets", "puffy face and eyes", "brittle nails"],
}


def _humanize(term: str) -> str:
    cleaned = term.replace("_", " ").strip()
    if cleaned == "burning micturition":
        return "burning sensation while urinating"
    if cleaned == "polyuria":
        return "urinating much more often than usual"
    if cleaned == "diarrhoea":
        return "loose or watery stools"
    if cleaned == "altered sensorium":
        return "confusion or unusual drowsiness"
    if cleaned == "toxic look (typhos)":
        return "severe exhaustion or looking very unwell"
    if cleaned == "dischromic patches":
        return "discolored patches on the skin"
    return cleaned


def assess_prediction_confidence(
    ranked: list[dict],
    recognized_symptoms: list[str],
) -> tuple[ConfidenceTier, str, list[str]]:
    """Return (confidence_tier, note, follow_up_questions) for a ranked prediction."""
    if not ranked:
        return (
            "low",
            "Not enough recognized symptoms to rank matches reliably. Add more symptoms or speak with a clinician.",
            [],
        )

    top_prob = float(ranked[0].get("probability", 0.0))
    second_prob = float(ranked[1].get("probability", 0.0)) if len(ranked) > 1 else 0.0
    gap = top_prob - second_prob
    count = len(recognized_symptoms)
    recognized_set = {s.lower().strip() for s in recognized_symptoms}

    if count <= 2:
        tier: ConfidenceTier = "low"
        note = (
            f"Only {count} symptom{'s were' if count == 1 else ' was'} entered. "
            "Many conditions overlap with just 1–2 symptoms—add duration, severity, or related symptoms for a better educational match."
        )
    elif top_prob < 0.35 or gap < 0.08:
        tier = "low"
        note = (
            "Top matches are very close or spread out. Treat these scores as broad educational possibilities and review the follow-up questions below."
        )
    elif top_prob < 0.65 or count == 3 or gap < 0.20:
        tier = "moderate"
        note = (
            "Moderate model match. Scores reflect pattern similarity in an academic dataset—not confirmed clinical probability."
        )
    else:
        tier = "high"
        note = (
            "Strong pattern match within this academic dataset. Still confirm with a licensed doctor because symptoms alone cannot diagnose."
        )

    # Suggest up to 3 targeted clarifying questions contrasting the top 2 matches.
    # Fall back to IDF-ranked symptoms from dataset.csv so all 41 diseases are covered.
    from backend.ml.reranker import get_distinguishing_symptoms

    questions: list[str] = []
    seen_terms: set[str] = set()
    for candidate in ranked[:2]:
        disease_name = str(candidate.get("disease", "")).strip()
        key = disease_name.lower()
        terms = list(DISTINGUISHING_SYMPTOMS.get(key, []))
        if not terms:
            terms = get_distinguishing_symptoms(
                disease_name,
                exclude=recognized_set | seen_terms,
                limit=3,
            )
        for symptom in terms:
            if symptom in recognized_set or symptom in seen_terms:
                continue
            seen_terms.add(symptom)
            questions.append(
                f"Are you also experiencing {_humanize(symptom)}? (commonly helps separate {disease_name or 'top matches'})"
            )
            if len(questions) >= 3:
                return tier, note, questions

    if (count <= 2 or tier == "low") and len(questions) < 2:
        questions.append(
            "How many days have these symptoms lasted, and are they getting better, staying the same, or worsening?"
        )

    return tier, note, questions
