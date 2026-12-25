# Med-Predict

**Med-Predict** is a full-stack symptom checking, disease prediction, and patient health tracking web application built with **Next.js 16**, **FastAPI**, **XGBoost**, and **Prisma**.

> **Medical Disclaimer:** Med-Predict is for informational and educational use only. It does **not** provide definitive medical diagnoses, prescriptions, or treatment advice. Always consult a licensed healthcare professional, and seek immediate emergency care for severe symptoms.

---

## Key Features

- **Email & Password Authentication**
  - Private email and password accounts only—no third-party or social logins.
  - Passwords hashed with `bcryptjs` (12 salt rounds).
  - HTTP-only, `SameSite=Lax` signed JWT cookies (`jose`) backed by database `Session` records for instant revocation.
  - Server-side route protection via Next.js 16 `proxy.ts`, `zod` input validation, and sliding-window rate limiting on auth endpoints.
- **Interactive Patient Dashboard**
  - Clean light clinical-blue responsive interface with a collapsible mobile navigation drawer.
  - Real-time KPI cards (`Total Checks`, `Profile Complete %`, `Saved Conditions`), severity donut chart, breakdown bars, searchable recent checks, dynamic monthly calendar, and reminders.
- **Symptom Checker & Disease Prediction**
  - Searchable symptom chips served directly from the trained `XGBoost` model (`131` normalized symptoms across `41` conditions).
  - Deterministic emergency red-flag screening (e.g., `chest pain` + `breathlessness`, `slurred speech`, `loss of consciousness`, `severe bleeding`) that stops normal prediction and displays an immediate warning.
  - Ranked probable conditions with percentage bars, automatically saved to the patient's account history.
- **Patient Profile & Check History**
  - Edit `Full Name`, `Date of Birth`, `Sex`, `Pre-existing Conditions`, and `Allergies`, persisted in SQLite.
  - View all saved checks, symptoms, notes, and ranked results under the **Reports** tab.
- **Local MedGemma Text Generation Utility**
  - Standalone Apple Silicon (`mlx`) helper in `backend/ml/medgemma.py` for offline text generation experiments.

---

## Architecture

```mermaid
flowchart LR
    U["Patient Browser"] --> N["Next.js 16 Frontend<br/>(localhost:3000)"]
    N --> P["Prisma ORM + SQLite<br/>(Users, Profiles, Sessions, Checks)"]
    N -->|"Server-side API Proxy"| F["FastAPI Backend<br/>(127.0.0.1:8000)"]
    F --> R["Red-Flag Checker<br/>(Emergency Rules)"]
    F --> M["XGBoost Classifier<br/>(xgb_disease_model.joblib)"]
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Next.js 16 (App Router, Turbopack), React 19, TypeScript, Tailwind CSS v4, Lucide Icons |
| **Auth & Validation** | `bcryptjs`, `jose`, `zod`, Next.js `proxy.ts` |
| **Database** | Prisma ORM v6 + SQLite (local; switchable to PostgreSQL via `DATABASE_URL`) |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2 |
| **Machine Learning** | `XGBoost`, `scikit-learn`, `pandas`, `joblib` |
| **Testing & Tooling** | `pytest`, ESLint, TypeScript (`tsc`) |

---

## Project Structure

```text
Med-Predict/
├── backend/
│   ├── main.py                     # FastAPI entrypoint (/health, /symptoms, /predict)
│   ├── config.py                   # Environment configuration
│   ├── ml/
│   │   ├── features.py             # Symptom normalization & model path
│   │   ├── train_model.py          # XGBoost training script
│   │   ├── ml_tool.py              # Callable top-k prediction wrapper
│   │   └── medgemma.py             # Standalone Apple Silicon MLX utility
│   └── tools/
│       └── red_flag_checker.py     # Deterministic emergency symptom rules
├── frontend/
│   ├── prisma/
│   │   ├── schema.prisma           # User, PatientProfile, Session, SymptomCheck
│   │   └── migrations/
│   └── src/
│       ├── app/
│       │   ├── login/page.tsx
│       │   ├── register/page.tsx
│       │   ├── dashboard/page.tsx
│       │   └── api/                # auth, profile, symptoms, checks endpoints
│       ├── components/             # AuthShell, Login/Register, Dashboard, SymptomCheck, Profile
│       ├── lib/                    # auth, prisma, rate-limit, validation
│       └── proxy.ts                # Next.js 16 route protection
├── data/
│   └── raw/                        # Symptom-disease CSV datasets (gitignored)
├── models/                         # Saved xgb_disease_model.joblib (gitignored)
├── tests/
│   └── test_ml.py
├── .env.example
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites
- **Python 3.12** (3.11+ supported)
- **Node.js 20+** and **npm**

### 1. Clone the Repository

```bash
git clone https://github.com/DjAhnaf17/Med-Predict.git
cd Med-Predict
```

### 2. Set Up the Backend & Train the Model

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Place a symptom-disease CSV inside `data/raw/` (with a `disease`, `prognosis`, or `label` column and either a quoted symptom list, numbered `Symptom_1..N` columns, or 0/1 symptom columns). If no CSV is present, the trainer uses a small synthetic demo dataset.

```bash
python backend/ml/train_model.py
```

This generates `models/xgb_disease_model.joblib`.

### 3. Start the FastAPI Server

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- API URL: `http://127.0.0.1:8000`
- Swagger Docs: `http://127.0.0.1:8000/docs`

### 4. Set Up the Frontend & Database

In a second terminal:

```bash
cd frontend
npm install
cp .env.example .env
```

Generate a random `AUTH_SECRET` and paste it into `frontend/.env`:

```bash
node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
```

Apply database migrations and generate the Prisma client:

```bash
npx prisma migrate dev
```

*(Optional)* Browse database records visually with Prisma Studio:

```bash
npx prisma studio
```

### 5. Start the Frontend

```bash
npm run dev
```

Open **`http://localhost:3000`**, create an account with your email and password, and use the **Dashboard**, **Symptom Check**, **Reports**, and **Profile** views.

---

## Environment Variables

### Backend (`.env` / `.env.example`)

```env
GOOGLE_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
MODEL_REASONING=gemini-2.5-pro
MODEL_FAST=gemini-2.5-flash
MAX_TRIAGE_RETRIES=2
MAX_RAG_RETRIES=2
MAX_SAFETY_RETRIES=2
```

### Frontend (`frontend/.env` / `frontend/.env.example`)

```env
DATABASE_URL="file:./dev.db"
AUTH_SECRET="replace-with-a-secure-random-32-byte-hex-secret"
BACKEND_API_URL="http://127.0.0.1:8000"
```

To deploy with **PostgreSQL** (e.g., Supabase or Neon), change `provider = "postgresql"` in `frontend/prisma/schema.prisma`, set `DATABASE_URL` in your deployment environment, and run migrations.

---

## API Reference

### FastAPI Backend (`http://127.0.0.1:8000`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health status, loaded model flag, symptom/disease counts |
| `GET` | `/symptoms` | Normalized symptom vocabulary from the trained model |
| `POST` | `/predict` | Deterministic red-flag check and ranked `XGBoost` predictions |

### Next.js API Routes (`http://localhost:3000`)

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/api/auth/register` | No | Register user, initialize `PatientProfile`, issue session cookie |
| `POST` | `/api/auth/login` | No | Verify credentials and start session |
| `POST` | `/api/auth/logout` | No | Revoke DB session and clear cookie |
| `GET` | `/api/auth/me` | Yes | Return authenticated user profile (without `passwordHash`) |
| `GET` / `PATCH` | `/api/profile` | Yes | Fetch or update patient profile fields |
| `GET` | `/api/symptoms` | Yes | Proxy symptom vocabulary from FastAPI |
| `GET` / `POST` | `/api/checks` | Yes | Fetch check history or run a prediction and save to SQLite |

---

## Verification

```bash
# Backend unit tests
source .venv/bin/activate
python -m pytest -q

# Frontend lint, typecheck, and production build
cd frontend
npm run lint
npx tsc --noEmit
npm run build
```

---

## Local MedGemma Utility (Apple Silicon)

With access to Google's gated MedGemma model, sign in via `hf auth login` and run once to create a local 4-bit MLX copy:

```bash
python -m backend.ml.medgemma --prepare
python -m backend.ml.medgemma "Reply with only the word READY."
```

---

## Security Notes

- Never commit `.env`, `frontend/.env`, `dev.db`, or private patient datasets.
- Only load trusted `.joblib` model artifacts.
- Keep deterministic red-flag checks enabled for critical emergency symptoms.
