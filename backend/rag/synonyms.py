"""Layperson medical synonym expansion & dataset spelling normalization for RAG."""

from __future__ import annotations

import re

# Normalize common dataset typos & everyday layperson phrasing -> canonical medical terms
SYNONYM_GROUPS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("burning chest", "heartburn", "acid reflux", "sour taste", "acidity"), ("gerd", "acid reflux")),
    (("spinning head", "room spinning", "positional dizziness", "paroymsal"), ("vertigo", "bppv", "paroxysmal")),
    (("yellow eyes", "yellow skin", "dark urine", "bilirubin"), ("jaundice", "cholestasis", "hepatitis")),
    (("mosquito fever", "low platelets", "pain behind eyes", "breakbone"), ("dengue",)),
    (("shivering fever", "chills sweating", "recurrent chills"), ("malaria",)),
    (("sustained fever", "enteric fever"), ("typhoid",)),
    (("high sugar", "frequent thirst", "excessive urination", "blood glucose"), ("diabetes",)),
    (("low sugar", "sugar crash", "shakiness sweating dizzy"), ("hypoglycemia",)),
    (("high bp", "high blood pressure", "elevated pressure"), ("hypertension",)),
    (("overactive thyroid", "fast heartbeat heat", "high thyroid"), ("hyperthyroidism",)),
    (("underactive thyroid", "low thyroid", "feeling cold tired"), ("hypothyroidism",)),
    (("burning pee", "painful urination", "burning urination", "bladder infection", "uti"), ("urinary tract infection", "uti")),
    (("piles", "hemmorhoids", "hemorrhoids", "rectal bleeding"), ("hemorrhoids", "piles")),
    (("stomach ulcer", "gnawing stomach", "peptic ulcer diseae"), ("peptic ulcer", "ulcer")),
    (("knee wear", "osteoarthristis", "cartilage wear"), ("osteoarthritis",)),
    (("joint stiffness", "swollen joints"), ("arthritis", "osteoarthritis")),
    (("neck stiffness", "stiff neck", "pinched nerve neck"), ("cervical spondylosis",)),
    (("throbbing headache", "light sensitivity", "one sided headache"), ("migraine",)),
    (("wheezing", "tight chest", "short of breath asthma", "inhaler"), ("bronchial asthma", "asthma")),
    (("runny nose", "sneezing cold", "stuffy nose"), ("common cold",)),
    (("wet cough fever", "lung infection", "chest infection"), ("pneumonia",)),
    (("cough blood", "night sweats", "weight loss cough", "tb"), ("tuberculosis", "tb")),
    (("loose motion", "stomach flu", "food poisoning", "diarrhea vomiting"), ("gastroenteritis",)),
    (("chest pressure", "left arm pain", "heart emergency"), ("heart attack",)),
    (("one side weakness", "facial droop", "slurred speech", "stroke", "brain bleed"), ("paralysis", "brain hemorrhage", "stroke")),
    (("ringworm", "red itchy ring", "tinea", "skin fungus"), ("fungal infection",)),
    (("silvery scales", "scaly elbows", "plaque rash"), ("psoriasis",)),
    (("pimples", "blackheads", "whiteheads", "breakouts"), ("acne",)),
    (("honey crusted sores", "weeping sores"), ("impetigo",)),
    (("blisters itchy fever", "varicella", "chickenpox"), ("chicken pox", "varicella")),
    (("bulging leg veins", "swollen leg veins", "aching heavy legs"), ("varicose veins",)),
    (("medicine rash", "pill allergy", "medication allergy"), ("drug reaction",)),
    (("pollen", "hay fever", "hives", "dust allergy"), ("allergy",)),
    (("hiv", "immunodeficiency"), ("aids", "hiv")),
    (("hep a", "waterborne jaundice"), ("hepatitis a",)),
    (("hep b", "hbv"), ("hepatitis b",)),
    (("hep c", "hcv"), ("hepatitis c",)),
    (("hep d", "hdv", "delta hepatitis"), ("hepatitis d",)),
    (("hep e", "hev"), ("hepatitis e",)),
    (("alcohol liver", "liver inflammation alcohol"), ("alcoholic hepatitis",)),
    (("bile blockage", "pale stools", "persistent itching liver"), ("chronic cholestasis",)),
]

CANONICAL_REPLACEMENTS: dict[str, str] = {
    "paroymsal": "paroxysmal",
    "hemmorhoids": "hemorrhoids",
    "osteoarthristis": "osteoarthritis",
    "diseae": "disease",
    "chickenpox": "chicken pox",
    "heartburn": "gerd acidity",
}


def normalize_text(text: str) -> str:
    lowered = re.sub(r"\s+", " ", text.casefold()).strip()
    for typo, fixed in CANONICAL_REPLACEMENTS.items():
        if typo in lowered:
            lowered = lowered.replace(typo, fixed)
    return lowered


def expand_query(query: str) -> tuple[str, list[str]]:
    """Expand a user query with matched medical synonyms while keeping original terms."""
    norm = normalize_text(query)
    added: list[str] = []
    seen: set[str] = set()

    for triggers, expansions in SYNONYM_GROUPS:
        if any(t in norm for t in triggers):
            for exp in expansions:
                if exp not in norm and exp not in seen:
                    seen.add(exp)
                    added.append(exp)

    expanded = f"{norm} {' '.join(added)}".strip() if added else norm
    return expanded, added
