import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "xgb_disease_model.joblib"


def normalize(symptom: str) -> str:
    return " ".join(re.split(r"[\s_-]+", symptom.strip().casefold())).strip()
