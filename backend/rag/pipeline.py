"""Research-only retrieval with extractive, source-checked answers."""
import argparse
import json
import re

from backend.ml.features import normalize
from backend.ml.medgemma import generate_text
from backend.ml.ml_tool import predict_disease_ml
from .disease_index import retrieve


def checked_excerpt(record):
    sentences = re.split(r"(?<=[.!?])\s+", record["description"].strip())[:9]
    choices = {str(i): sentence for i, sentence in enumerate(sentences, 1) if sentence}
    prompt = (
        "Select the sentence that best defines " + record["disease"] +
        ". Reply with its number only, or 0 if none defines it.\n" +
        "\n".join(f"{key}. {sentence}" for key, sentence in choices.items())
    )
    selection = generate_text(prompt, choices=["0", *choices]).strip()
    if selection not in choices:
        return None
    return {"excerpt": choices[selection], "source": record["source"]}


def analyze(symptoms: list[str]):
    predictions = predict_disease_ml(symptoms, strict=True)
    labels = [item["disease"] for item in predictions]
    query = ", ".join(normalize(s) for s in symptoms)
    matches = retrieve(query, candidates=labels)
    if len(matches) != len(labels):
        raise ValueError("Classifier labels and reference index differ. Rebuild the index.")
    evidence = checked_excerpt(matches[0])
    return {
        "notice": "Research demo only. Scores are uncalibrated. No diagnosis or triage.",
        "predictions": predictions,
        "references": [{k: row[k] for k in ("disease", "distance", "source", "description")} for row in matches],
        "evidence": evidence,
        "status": "source_matched" if evidence else "abstained",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symptoms", nargs="+")
    print(json.dumps(analyze(parser.parse_args().symptoms), indent=2))
