# Med-Predict Phase 1

Use Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python backend/ml/train_model.py
python -m pytest -q
python -c 'from backend.ml.ml_tool import predict_disease_ml; print(predict_disease_ml(["fever", "cough", "body aches"]))'
```

Copy `.env.example` to `.env` for optional API settings. Local training and inference require no keys.

Place a CSV in `data/raw/` or pass its path to the trainer. Use a disease, prognosis or label column and either a quoted symptom list, numbered Symptom_1, Symptom_2 columns, or one 0/1 column per symptom.

```csv
disease,symptoms
A,"fever,cough"
B,"dry skin,itching"
```

Without a CSV, training uses 30 synthetic examples in memory. Training replaces
`models/xgb_disease_model.joblib`. Only load trusted artifacts. Predictions
ignore unknown symptoms and reject input with no matches. The top results retain
their probabilities across all classes. The model has no clinical validation.

## Local MedGemma text generation

On Apple silicon with access to Google's gated model, activate the venv,
install requirements, and authenticate with `hf auth login`. Run once to
download the original weights and create a local 4-bit MLX copy:

```sh
python -m backend.ml.medgemma --prepare
```

For subsequent offline text prompts run
`python -m backend.ml.medgemma "Reply with only the word READY."`.
This standalone development tool does not process images or retrieve documents.
