"""Deterministic emergency red-flag symptom checker."""

from typing import Optional

from backend.ml.features import normalize

SINGLE_RED_FLAGS: dict[str, str] = {
    "slurred speech": "Possible signs of a stroke. Call emergency services immediately.",
    "facial drooping": "Possible signs of a stroke. Call emergency services immediately.",
    "loss of consciousness": "Loss of consciousness requires immediate emergency care.",
    "unconscious": "Loss of consciousness requires immediate emergency care.",
    "severe bleeding": "Severe bleeding requires immediate emergency medical attention.",
    "bluish lips": "Signs of severe oxygen deprivation. Seek emergency care immediately.",
    "trouble breathing": "Severe breathing difficulty requires urgent medical evaluation.",
    "anaphylaxis": "Possible severe allergic reaction. Seek emergency care immediately.",
    "suicidal": "Please reach out to local emergency services or a crisis helpline right away.",
}

COMBO_RED_FLAGS: list[tuple[set[str], str]] = [
    (
        {"chest pain", "breathlessness"},
        "Chest pain with shortness of breath can be an emergency. Seek urgent care immediately.",
    ),
    (
        {"chest pain", "shortness of breath"},
        "Chest pain with shortness of breath can be an emergency. Seek urgent care immediately.",
    ),
    (
        {"chest pain", "sweating"},
        "Chest pain with sweating warrants immediate emergency medical assessment.",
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
