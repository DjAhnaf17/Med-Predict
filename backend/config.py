import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_REASONING = os.getenv("MODEL_REASONING")
MODEL_FAST = os.getenv("MODEL_FAST")
MAX_TRIAGE_RETRIES = int(os.getenv("MAX_TRIAGE_RETRIES", "2"))
MAX_RAG_RETRIES = int(os.getenv("MAX_RAG_RETRIES", "2"))
MAX_SAFETY_RETRIES = int(os.getenv("MAX_SAFETY_RETRIES", "2"))

MEDGEMMA_MODEL_ID = os.getenv("MEDGEMMA_MODEL_ID", "google/medgemma-1.5-4b-it")

# Set by the standalone Vercel entry point only.
PORTABLE_ASSETS = os.getenv("MED_PREDICT_ASSETS")
