"""Deterministic emergency red-flag symptom checker."""

from typing import Optional

from backend.ml.features import normalize

SINGLE_RED_FLAGS: dict[str, str] = {
    "slurred speech": "Possible signs of a stroke. Call 911 (US/Canada) or 108 / 112 (India) immediately.",
    "facial drooping": "Possible signs of a stroke. Call 911 (US/Canada) or 108 / 112 (India) immediately.",
    "one sided weakness": "Sudden weakness on one side can indicate a stroke. Seek emergency care immediately.",
    "weakness of one body side": "Sudden weakness on one side can indicate a stroke. Seek emergency care immediately.",
    "loss of consciousness": "Loss of consciousness requires immediate emergency care.",
    "unconscious": "Loss of consciousness requires immediate emergency care.",
    "coma": "Loss of consciousness requires immediate emergency care.",
    "severe bleeding": "Severe bleeding requires immediate emergency medical attention.",
    "coughing blood": "Coughing up blood needs urgent emergency medical evaluation.",
    "vomiting blood": "Vomiting blood needs urgent emergency medical evaluation.",
    "blood in sputum": "Coughing up blood requires prompt urgent medical assessment.",
    "bluish lips": "Signs of low oxygen levels. Seek emergency care immediately.",
    "trouble breathing": "Severe breathing difficulty requires urgent medical evaluation.",
    "shortness of breath at rest": "Breathing difficulty at rest requires urgent emergency care.",
    "anaphylaxis": "Possible severe allergic reaction. Call emergency services immediately.",
    "swollen throat": "Throat or airway swelling can be life-threatening. Call emergency services immediately.",
    "suicidal": "Please reach out to local emergency services or a crisis helpline right away.",
}

COMBO_RED_FLAGS: list[tuple[set[str], str]] = [
    (
        {"chest pain", "breathlessness"},
        "Chest pain with shortness of breath can be an emergency. Call 911 or 108 / 112 immediately.",
    ),
    (
        {"chest pain", "shortness of breath"},
        "Chest pain with shortness of breath can be an emergency. Call 911 or 108 / 112 immediately.",
    ),
    (
        {"chest pain", "sweating"},
        "Chest pain with sweating warrants immediate emergency medical assessment.",
    ),
    (
        {"chest pain", "vomiting"},
        "Chest pain with vomiting warrants immediate emergency medical assessment.",
    ),
    (
        {"high fever", "stiff neck"},
        "High fever with a stiff neck needs urgent emergency evaluation (possible meningitis).",
    ),
    (
        {"high fever", "altered sensorium"},
        "High fever with confusion or altered awareness requires immediate emergency care.",
    ),
    (
        {"high fever", "confusion"},
        "High fever with confusion requires immediate emergency care.",
    ),
    (
        {"severe abdominal pain", "vomiting"},
        "Severe abdominal pain with persistent vomiting needs urgent medical evaluation.",
    ),
    (
        {"yellowish skin", "dark urine", "coma"},
        "Acute liver warning signs require immediate emergency hospitalization.",
    ),
]


def check_red_flags(symptoms: list[str], notes: str = "") -> tuple[bool, Optional[str]]:
    """Return (is_emergency, reason) using deterministic rules."""
    normalized_set = {normalize(s) for s in symptoms if s.strip()}
    normalized_notes = normalize(notes) if notes else ""
    combined_text = " ".join(sorted(normalized_set)) + " " + normalized_notes

    for phrase, reason in SINGLE_RED_FLAGS.items():
        if phrase in combined_text:
            return True, reason

    for combo, reason in COMBO_RED_FLAGS:
        if all(term in combined_text for term in combo):
            return True, reason

    return False, None
