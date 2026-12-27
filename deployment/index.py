"""Vercel Python entry point, copied to app.py during packaging."""
import os
from pathlib import Path

os.environ["MED_PREDICT_ASSETS"] = str(Path(__file__).resolve().parent / "assets")

from backend.main import app  # noqa: E402,F401
