"""Run with python backend/ml/train_model.py [path/to/dataset.csv]."""
import argparse
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from xgboost import XGBClassifier

if __package__:
    from .features import MODEL_PATH, ROOT, normalize
else:
    from features import MODEL_PATH, ROOT, normalize


def sample_data():
    """Synthetic fixtures for exercising the pipeline only."""
    examples = {
        "Cold": ["sneezing", "runny nose", "cough", "sore throat"],
        "Flu": ["fever", "body aches", "cough", "fatigue"],
        "Migraine": ["headache", "nausea", "light sensitivity", "dizziness"],
        "Allergy": ["itchy eyes", "sneezing", "runny nose", "itching"],
        "Gastroenteritis": ["diarrhea", "nausea", "vomiting", "abdominal pain"],
        "Eczema": ["itching", "dry skin", "rash", "redness"],
    }
    return pd.DataFrame(
        [(label, ", ".join(s for s in symptoms if s != omitted))
         for label, symptoms in examples.items() for omitted in [None, *symptoms]],
        columns=["disease", "symptoms"],
    )


def parse_data(frame):
    frame = frame.copy()
    frame.columns = [normalize(c) for c in frame.columns]
    target = next((c for c in ("disease", "prognosis", "label") if c in frame), None)
    if not target or frame.columns.has_duplicates:
        raise ValueError("Use unique columns and a disease, prognosis or label column.")
    labels = frame.pop(target).fillna("").astype(str).str.strip()
    if (labels == "").any() or labels.nunique() < 2:
        raise ValueError("Every row needs a label and at least two diseases are required.")
    cols = [c for c in frame if re.fullmatch(r"symptoms?( ?\d+)?", c)]
    if cols:
        rows = [{normalize(s) for cell in row for s in re.split(r"[,;|]", str(cell))} - {""}
                for row in frame[cols].fillna("").itertuples(index=False, name=None)]
    else:
        flags = frame.apply(pd.to_numeric, errors="coerce")
        if not flags.isin([0, 1]).all().all():
            raise ValueError("Expected symptoms, Symptom_1 etc., or binary symptom columns.")
        rows = [set(flags.columns[row == 1]) for row in flags.to_numpy()]
    if not all(rows):
        raise ValueError("Every row needs at least one symptom.")
    return rows, labels


def train(frame, output=MODEL_PATH, *, synthetic=False):
    rows, labels = parse_data(frame)
    symptoms = MultiLabelBinarizer()
    diseases = LabelEncoder()
    X = symptoms.fit_transform(rows)
    y = diseases.fit_transform(labels)
    model = XGBClassifier(n_estimators=60, max_depth=4, min_child_weight=0.1,
                          random_state=42, n_jobs=2)
    model.fit(X, y)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, symptom_encoder=symptoms, label_encoder=diseases,
                     synthetic=synthetic), output)
    print(f"Saved {output} ({len(y)} rows, {X.shape[1]} symptoms, {len(diseases.classes_)} diseases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path)
    path = parser.parse_args().csv
    if path is None:
        files = sorted((ROOT / "data/raw").glob("*.csv"))
        if len(files) > 1:
            parser.error("Multiple CSVs found. Pass the desired CSV path.")
        path = files[0] if files else None
    if path is None:
        print("No CSV found. Using synthetic demo data only.")
        train(sample_data(), synthetic=True)
    else:
        train(pd.read_csv(path))
