"""Hybrid IDF-weighted symptom-overlap reranker for sparse patient queries.

Why this exists:
  Tree classifiers trained on duplicated binary symptom vectors (where every
  unselected symptom is encoded as 0) heavily favor diseases with very few
  total symptoms when a user only enters 2–4 symptoms (e.g. ["high fever",
  "headache", "joint pain"] wrongly favoring Hepatitis D or Paralysis over
  Dengue). Blending calibrated ML probabilities with IDF-weighted symptom
  overlap fixes sparse-query ranking without modifying the underlying model.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.ml.features import ROOT, normalize

DATASET_PATH = ROOT / "data" / "raw" / "dataset.csv"


@lru_cache(maxsize=2)
def _load_disease_profiles(
    dataset_path_str: str,
    mtime_ns: int = 0,
) -> tuple[dict[str, set[str]], dict[str, float]]:
    """Return (disease -> symptom set, symptom -> IDF weight) from dataset.csv."""
    _ = mtime_ns
    path = Path(dataset_path_str)
    if not path.exists():
        return {}, {}

    profiles: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if not row or not row[0].strip():
                continue
            disease = row[0].strip()
            for cell in row[1:]:
                token = normalize(cell)
                if token:
                    profiles[disease].add(token)

    num_diseases = max(1, len(profiles))
    df: Counter[str] = Counter()
    for sym_set in profiles.values():
        df.update(sym_set)

    # Smooth IDF: rare, distinguishing symptoms (e.g., "pain behind the eyes",
    # "burning micturition") carry more signal than generic ones ("fatigue").
    idf: dict[str, float] = {
        sym: math.log((num_diseases + 1.0) / (count + 1.0)) + 1.0
        for sym, count in df.items()
    }
    return dict(profiles), idf


def get_disease_profiles(
    dataset_path: Path = DATASET_PATH,
) -> tuple[dict[str, set[str]], dict[str, float]]:
    if not dataset_path.exists():
        return {}, {}
    return _load_disease_profiles(str(dataset_path), dataset_path.stat().st_mtime_ns)


def get_distinguishing_symptoms(
    disease: str,
    exclude: set[str],
    limit: int = 3,
    dataset_path: Path = DATASET_PATH,
) -> list[str]:
    """Return highest-IDF symptoms for a disease not yet selected by the user."""
    profiles, idf = get_disease_profiles(dataset_path)
    target_key = disease.strip().lower()
    matched = next(
        (syms for name, syms in profiles.items() if name.strip().lower() == target_key),
        None,
    )
    if not matched:
        return []
    candidates = [s for s in matched if s not in exclude]
    candidates.sort(key=lambda s: (-idf.get(s, 1.0), s))
    return candidates[:limit]


def rerank_with_symptom_overlap(
    ml_predictions: list[dict[str, Any]],
    recognized_symptoms: list[str],
    top_k: int = 5,
    dataset_path: Path = DATASET_PATH,
) -> list[dict[str, Any]]:
    """Blend full-vocabulary ML probabilities with IDF-weighted symptom overlap."""
    profiles, idf = get_disease_profiles(dataset_path)
    if not profiles or not recognized_symptoms:
        return ml_predictions[:top_k]

    query_set = {normalize(s) for s in recognized_symptoms if normalize(s)}
    if not query_set:
        return ml_predictions[:top_k]

    total_query_idf = sum(idf.get(s, 1.0) for s in query_set) or 1.0
    ml_map = {str(p["disease"]): float(p.get("probability", 0.0)) for p in ml_predictions}

    scored: list[tuple[str, float]] = []
    for disease, d_syms in profiles.items():
        if not d_syms:
            continue
        matched = query_set & d_syms
        if not matched:
            continue

        matched_idf = sum(idf.get(s, 1.0) for s in matched)
        total_disease_idf = sum(idf.get(s, 1.0) for s in d_syms) or 1.0

        # Recall of user's entered symptoms (primary: did the disease actually explain them?)
        query_recall = matched_idf / total_query_idf
        # Precision / specificity (secondary: prefer tighter matches when recall ties)
        disease_coverage = matched_idf / total_disease_idf
        overlap_score = 0.78 * query_recall + 0.22 * disease_coverage

        ml_prob = ml_map.get(disease, 0.0)
        # Sparse queries (<= 4 symptoms) suffer heavily from "missing=0" bias in XGBoost;
        # lean more on overlap when sparse, more on ML when detailed.
        if len(query_set) <= 4:
            blended = 0.78 * overlap_score + 0.22 * ml_prob
        else:
            blended = 0.55 * overlap_score + 0.45 * ml_prob

        scored.append((disease, blended))

    if not scored:
        return ml_predictions[:top_k]

    scored.sort(key=lambda item: item[1], reverse=True)
    # Use gentle temperature-scaled softmax only over top matches so percentages
    # reflect realistic relative strength without claiming 99% certainty on 2 symptoms.
    top_slice = scored[: max(top_k, 8)]
    temp = 0.22 if len(query_set) <= 3 else 0.16
    max_s = top_slice[0][1]
    exps = [(d, math.exp((s - max_s) / temp)) for d, s in top_slice]
    denom = sum(v for _, v in exps) or 1.0

    # Dampen absolute peak slightly on very sparse queries (<= 2 symptoms)
    # to keep confidence honest when many illnesses share generic symptoms.
    damp = 0.70 if len(query_set) == 1 else (0.85 if len(query_set) == 2 else 1.0)
    results = [
        {"disease": d, "probability": round((v / denom) * damp, 4)}
        for d, v in exps[:top_k]
    ]
    return results
