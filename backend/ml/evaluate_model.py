"""Audit dataset duplication and evaluate ML accuracy without data leakage.

Usage:
  python3 backend/ml/evaluate_model.py --audit-only
  python3 backend/ml/evaluate_model.py [path/to/dataset.csv]

The Kaggle-style symptom CSV often repeats identical symptom patterns ~16x each.
Splitting randomly leaks identical patterns into both train and test sets and
produces misleading ~99% accuracy. This script deduplicates exact patterns before
running cross-validation so metrics reflect true generalization.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data/raw/dataset.csv"


def audit_csv(csv_path: Path) -> dict:
    """Stdlib-only audit of raw rows vs unique symptom combinations."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        rows = [row for row in reader if row and row[0].strip()]

    disease_counts: Counter[str] = Counter()
    unique_patterns: set[tuple[str, tuple[str, ...]]] = set()
    unique_per_disease: Counter[str] = Counter()
    symptom_vocab: set[str] = set()

    for row in rows:
        disease = row[0].strip()
        symptoms = tuple(
            sorted(
                {
                    " ".join(cell.strip().lower().replace("_", " ").split())
                    for cell in row[1:]
                    if cell.strip()
                }
            )
        )
        disease_counts[disease] += 1
        symptom_vocab.update(symptoms)
        key = (disease, symptoms)
        if key not in unique_patterns:
            unique_patterns.add(key)
            unique_per_disease[disease] += 1

    per_disease_unique = list(unique_per_disease.values()) or [0]
    duplication_factor = (len(rows) / len(unique_patterns)) if unique_patterns else 0.0

    return {
        "csv_path": str(csv_path),
        "columns": len(header),
        "raw_rows": len(rows),
        "unique_patterns": len(unique_patterns),
        "duplication_factor": round(duplication_factor, 2),
        "diseases": len(disease_counts),
        "unique_symptoms": len(symptom_vocab),
        "min_unique_patterns_per_disease": min(per_disease_unique),
        "avg_unique_patterns_per_disease": round(sum(per_disease_unique) / len(per_disease_unique), 2),
        "max_unique_patterns_per_disease": max(per_disease_unique),
        "warning": (
            "Dataset has heavy exact-row duplication; always evaluate on deduplicated "
            "unique symptom combinations to avoid train/test leakage."
            if duplication_factor > 1.5
            else "Low duplication detected."
        ),
    }


def evaluate_deduplicated(csv_path: Path, folds: int = 5) -> dict:
    """Run StratifiedKFold on deduplicated unique patterns (Top-1, Top-3, Macro-F1, Brier)."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
    from xgboost import XGBClassifier

    from backend.ml.train_model import parse_data

    df = pd.read_csv(csv_path)
    rows, labels = parse_data(df)

    dedup_seen: set[tuple[str, tuple[str, ...]]] = set()
    uniq_rows: list[set[str]] = []
    uniq_labels: list[str] = []
    for sym_set, label in zip(rows, labels):
        key = (str(label), tuple(sorted(sym_set)))
        if key in dedup_seen:
            continue
        dedup_seen.add(key)
        uniq_rows.append(sym_set)
        uniq_labels.append(str(label))

    mlb = MultiLabelBinarizer()
    le = LabelEncoder()
    X = mlb.fit_transform(uniq_rows)
    y = le.fit_transform(uniq_labels)

    min_class = int(pd.Series(y).value_counts().min())
    effective_folds = max(2, min(folds, min_class))
    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=42)

    top1_hits = 0
    top3_hits = 0
    total = 0
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    brier_sum = 0.0

    for train_idx, test_idx in skf.split(X, y):
        model = XGBClassifier(
            n_estimators=60,
            max_depth=4,
            min_child_weight=0.1,
            random_state=42,
            n_jobs=2,
        )
        model.fit(X[train_idx], y[train_idx])
        probs = model.predict_proba(X[test_idx])
        preds = probs.argmax(axis=1)

        for i, true_label in enumerate(y[test_idx]):
            top3 = probs[i].argsort()[::-1][:3]
            if int(preds[i]) == int(true_label):
                top1_hits += 1
            if int(true_label) in top3:
                top3_hits += 1
            one_hot = np.zeros(probs.shape[1], dtype=float)
            one_hot[true_label] = 1.0
            brier_sum += float(np.sum((probs[i] - one_hot) ** 2))
            y_true_all.append(int(true_label))
            y_pred_all.append(int(preds[i]))
            total += 1

    return {
        "effective_folds": effective_folds,
        "evaluated_unique_rows": total,
        "top1_accuracy": round(top1_hits / total, 4),
        "top3_recall": round(top3_hits / total, 4),
        "macro_f1": round(float(f1_score(y_true_all, y_pred_all, average="macro")), 4),
        "multiclass_brier_score": round(brier_sum / total, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    result = {"audit": audit_csv(args.csv)}
    if not args.audit_only:
        result["cv_deduplicated"] = evaluate_deduplicated(args.csv, folds=args.folds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
