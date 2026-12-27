"""English phrase matching for a research demo. Always require human review."""
import re
from functools import lru_cache

import joblib
from backend.config import PORTABLE_ASSETS
from backend.portable import index


from backend.ml.features import MODEL_PATH, normalize
from backend.tools.red_flag_checker import check_red_flags

ALIASES = {
    "headaches": "headache", "coughing": "cough", "tired": "fatigue",
    "nauseous": "nausea", "itchy": "itching", "rash": "skin rash",
    "dizzy": "dizziness", "diarrhea": "diarrhoea", "throwing up": "vomiting",
    "watery eyes": "watering from eyes", "stomach ache": "stomach pain",
    "short of breath": "breathlessness", "shortness of breath": "breathlessness",
}
URGENT = re.compile(
    r"\b(chest (pain|pressure|tightness)|breathlessness|short(ness)? of breath|"
    r"(trouble|difficulty) breathing|hard to breathe|can(?: not|not|['’]?t) (?:breathe|catch my breath)|"
    r"weakness of one body side|passed out|blue lips|slurred speech|"
    r"kill myself|hurt myself|overdose|coughing up blood)\b"
)


@lru_cache
def vocabulary():
    if PORTABLE_ASSETS:
        return tuple(index().terms)
    return tuple(map(str, joblib.load(MODEL_PATH)["symptom_encoder"].classes_))


@lru_cache
def matcher():
    terms = set(vocabulary()) | ALIASES.keys()
    return re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(terms, key=len, reverse=True))) + r")\b")


def extract(message, previous):
    found = dict.fromkeys(previous)
    for clause in re.split(r"[.;!?\n]|\b(?:but|however|although|i have|i feel)\b", normalize(message)):
        for match in matcher().finditer(clause):
            term = ALIASES.get(match.group(), match.group())
            if re.search(r"\b(no|not|without|denies|never|remove|don['’]t)\b", clause[:match.start()]):
                found.pop(term, None)
            elif term in vocabulary():
                found[term] = None
    return list(found)


def emergency(message, symptoms):
    text = normalize(message)
    return check_red_flags(symptoms, text)[0] or bool(URGENT.search(" ".join([text, *symptoms])))
