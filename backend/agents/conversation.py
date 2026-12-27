"""Resolve chat replies against a bounded symptom vocabulary."""
import re
from functools import lru_cache
from threading import Lock

from backend.agents.intake import emergency, extract, matcher, vocabulary
from backend.ml.features import normalize
from backend.ml.medgemma import generate_text
from backend.config import PORTABLE_ASSETS

generation_lock = Lock()


@lru_cache(maxsize=1)
def vectors(terms):
    from backend.rag.embeddings import embed
    return embed(list(terms))


def suggest(message, selected):
    """Only propose a vocabulary item. The user has to accept it."""
    if PORTABLE_ASSETS:
        return None
    from backend.rag.embeddings import embed
    terms = vocabulary()
    if not terms:
        return None
    similarities = vectors(terms) @ embed([message])[0]
    candidates = [terms[i] for i in similarities.argsort()[::-1]
                  if terms[i] not in selected and not emergency("", [terms[i]])][:8]
    if not candidates:
        return None
    choices = {str(i): term for i, term in enumerate(candidates, 1)}
    prompt = (
        "Map the speaker's own current symptom to an equivalent phrase. "
        "Choose 0 for questions, negation, uncertain matches or unrelated text. "
        "Do not infer additional symptoms. Return one digit.\n"
        + "\n".join(f"{i}. {term}" for i, term in choices.items())
        + f"\nSpeaker: {message}"
    )
    with generation_lock:
        digit = generate_text(prompt, choices=["0", *choices]).strip()
    return choices.get(digit)


def respond(message, previous, pending):
    text = normalize(message).strip(" .!?")
    accepted = text in {"yes", "yes please", "correct", "yeah", "yep", "that's right"}
    declined = text in {"no", "nope", "no thanks", "skip", "incorrect"}
    if pending in vocabulary() and (accepted or declined):
        terms = list(dict.fromkeys([*previous, pending])) if accepted else previous
        return terms, None, f"I added {pending}." if accepted else "I left that out."
    if text in {"hi", "hello", "hey", "help", "what can you do"}:
        return previous, None, "I can help match symptoms to dataset terms. Describe a fictional example in your own words."
    if text in {"what do you have", "what did i say", "what are my symptoms", "summary"}:
        return previous, None, "Selected so far: " + (", ".join(previous) or "nothing yet") + "."
    if text in {"clear", "clear symptoms", "remove all"}:
        return [], None, "I cleared the selected symptoms."
    if text in {"nothing", "none", "no more", "that's all", "no other symptoms"}:
        return previous, None, ""
    if re.search(r"\b(?:might throw up|feel like (?:throwing up|vomiting)|might vomit)\b", text):
        return previous, "nausea", "Do you mean nausea? If you actually vomited, type “vomiting” instead."
    terms = extract(message, previous)
    if "no fever" in text or "without fever" in text:
        terms = [t for t in terms if t not in ("mild fever", "high fever")]
    if re.search(r"\bfever\b", text) and not re.search(r"\b(high|mild|no|without|not) fever\b", text):
        return terms, "fever", "The dataset distinguishes mild and high fever. Which fits your example, or should we skip it?"
    if pending == "fever" and text in {"mild", "high"}:
        term = text + " fever"
        terms = [t for t in terms if t not in ("mild fever", "high fever")]
        return [*terms, term], None, f"I added {term}."
    if pending == "fever" and declined:
        return terms, None, "I left fever out."
    if text and not matcher().search(text):
        if len(text.split()) >= 2 and not re.search(r"\b(no|not|without|never|remove|don['’]t)\b", text):
            option = suggest(message, terms)
            if option:
                return terms, option, f"Did you mean “{option}”? Say yes to add it or no to leave it out."
        return terms, None, "I couldn’t match that message. Try a different description or select a term below."
    return terms, None, ""
