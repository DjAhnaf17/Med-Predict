# Med-Predict

An AI-assisted symptom checking, disease prediction, and patient health tracking application built with **Next.js 16**, **FastAPI**, **XGBoost**, and **Prisma**.

> **Medical Disclaimer:** Med-Predict is for informational and educational use only. It does **not** provide definitive medical diagnoses, prescriptions, or treatment advice. Always consult a licensed healthcare professional, and seek immediate emergency care for severe symptoms.

---

## Current Status

| Phase | Area | Status |
| :--- | :--- | :--- |
| **Phase 1** | Python environment, `XGBoost` disease classifier (`131` symptoms / `41` diseases), unit tests | Done |
| **Backend API** | FastAPI server (`/health`, `/symptoms`, `/predict`), CORS, deterministic red-flag checker | Done |
| **Frontend & Auth** | Next.js 16 App Router, email + password auth (`bcryptjs` + HTTP-only JWT cookies + DB sessions), light clinical-blue UI (`Login`, `Register`, `Dashboard`, `Symptom Check`, `Profile`, `Reports`) | Done |
| **Database** | Prisma ORM + SQLite (`User`, `PatientProfile`, `Session`, `SymptomCheck`) | Done |
| **Phase 2** | Agentic RAG pipeline (`Chroma` hybrid search + reranking over clinical guidelines) | Planned |
| **Phase 3** | LangGraph 5-agent workflow (Triage, Prediction, RAG, Recommendation, Safety) + SSE streaming | Planned |

---

## Architecture

```mermaid
flowchart LR
    U["Patient Browser"] --> N["Next.js 16 Frontend<br/>(Port 3000)"]
    N --> P["Prisma ORM + SQLite<br/>(Users, Profiles, Sessions, Checks)"]
    N -->|"Server-side API Proxy"| F["FastAPI Backend<br/>(Port 8000)"]
    F --> R["Red-Flag Checker<br/>(Emergency Bypass)"]
    F --> M["XGBoost Classifier<br/>(xgb_disease_model.joblib)"]
```

---

## Features

- **Email & Password Authentication Only**
  - No third-party/OAuth logins.
  - Passwords hashed with `bcryptjs` (12 salt rounds).
  - HTTP-only `SameSite=Lax` signed JWT cookies (`jose`) paired with database-backed `Session` records for revocation.
  - Route protection via Next.js 16 `proxy.ts` and sliding-window rate limiting on auth routes.
- **Patient Dashboard**
  - Clean responsive light-blue interface with collapsible mobile sidebar.
  - Live KPI cards (`Total Checks`, `Profile Complete %`, `Saved Conditions`), severity donut chart, breakdown bars, searchable recent checks, dynamic calendar, and reminders.
- **Interactive Symptom Check**
  - Searchable chips loaded directly from the trained model's symptom vocabulary.
  - Deterministic emergency red-flag check (e.g., `chest pain` + `breathlessness`, `slurred speech`, `loss of consciousness`, `severe bleeding`) that stops normal prediction and displays an emergency warning.
  - Ranked condition probabilities automatically saved to the patient's SQLite history.
- **Patient Profile & Reports**
  - Edit `Full Name`, `Date of Birth`, `Sex`, `Pre-existing Conditions`, and `Allergies` directly in SQLite.
  - Full saved check history under the `Reports` tab.
- **Optional Local MedGemma Helper**
  - Standalone Apple Silicon (`mlx`) script in `backend/ml/medgemma.py` for offline text generation experiments.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Next.js 16 (App Router, Turbopack), React 19, TypeScript, Tailwind CSS v4, Lucide Icons |
| **Auth & Validation** | `bcryptjs`, `jose`, `zod`, Next.js `proxy.ts` |
| **Database** | Prisma ORM v6 + SQLite (local dev; swappable to PostgreSQL for production) |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2 |
| **ML Layer** | `XGBoost`, `scikit-learn`, `pandas`, `joblib` |
| **Testing** | `pytest`, ESLint, TypeScript (`tsc`) |

---

## Project Structure

```text
Med-Predict/
├── backend/
│   ├── main.py                     # FastAPI entrypoint (/health, /symptoms, /predict)
│   ├── config.py                   # Environment config
│   ├── ml/
│   │   ├── features.py             # Symptom normalization & model path
│   │   ├── train_model.py          # XGBoost training script
│   │   ├── ml_tool.py              # Callable top-k prediction wrapper
│   │   └── medgemma.py             # Optional standalone Apple Silicon MLX helper
│   ├── tools/
│   │   └── red_flag_checker.py     # Deterministic emergency symptom rules
│   ├── agents/                     # Planned Phase 3 LangGraph agents
│   ├── graph/                      # Planned Phase 3 LangGraph state & workflow
│   └── rag/                        # Planned Phase 2 RAG ingest & retriever
├── frontend/
│   ├── prisma/
│   │   ├── schema.prisma           # User, PatientProfile, Session, SymptomCheck
│   │   └── migrations/
│   └── src/
│       ├── app/
│       │   ├── login/page.tsx
│       │   ├── register/page.tsx
│       │   ├── dashboard/page.tsx
│       │   └── api/                # auth, profile, symptoms, checks routes
│       ├── components/             # AuthShell, Login/Register, Dashboard, SymptomCheck, Profile
│       ├── lib/                    # auth, prisma, rate-limit, validation
│       └── proxy.ts                # Next.js 16 route protection
├── data/
│   ├── raw/                        # Place symptom-disease CSV datasets here (gitignored)
│   └── processed/
├── models/                         # Saved xgb_disease_model.joblib (gitignored)
├── tests/
│   └── test_ml.py
├── .env.example
├── requirements.txt
└── README.md
```

---

## Getting Started (Step-by-Step)

### Prerequisites
- **Python 3.12** (3.11+ supported)
- **Node.js 20+** and **npm**

### 1. Clone the Repository

```bash
git clone https://github.com/DjAhnaf17/Med-Predict.git
cd Med-Predict
```

### 2. Set Up the Python Backend & Train the ML Model

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cp .env.example .env             # Optional API keys for upcoming RAG/LLM phases
```

Place a symptom-disease CSV inside `data/raw/` (with a `disease`, `prognosis`, or `label` column and either a comma-separated symptom list, numbered `Symptom_1..N` columns, or 0/1 symptom columns). If no CSV is present, the trainer falls back to a small synthetic demo dataset.

```bash
python backend/ml/train_model.py
```

This creates `models/xgb_disease_model.joblib`.

### 3. Run the FastAPI Backend

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- API base URL: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 4. Set Up the Next.js Frontend & Database

Open a second terminal:

```bash
cd frontend
npm install
cp .env.example .env
```

Generate a secure `AUTH_SECRET` and set it inside `frontend/.env`:

```bash
node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
```

Create the local SQLite database and generate the Prisma client:

```bash
npx prisma migrate dev
```

*(Optional)* Inspect your database tables visually anytime with:

```bash
npx prisma studio
```

### 5. Run the Frontend

```bash
npm run dev
```

Open **`http://localhost:3000`** (redirects to `/login`), create an account with your email and password, and explore the **Dashboard**, **Symptom Check**, **Reports**, and **Profile** tabs.

---

## Environment Variables

### Root `.env` (`.env.example`)
Used by Python backend configuration (optional for local ML inference):

```env
GOOGLE_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
MODEL_REASONING=gemini-2.5-pro
MODEL_FAST=gemini-2.5-flash
MAX_TRIAGE_RETRIES=2
MAX_RAG_RETRIES=2
MAX_SAFETY_RETRIES=2
```

### Frontend `frontend/.env` (`frontend/.env.example`)

```env
DATABASE_URL="file:./dev.db"
AUTH_SECRET="replace-with-a-secure-random-32-byte-hex-secret"
BACKEND_API_URL="http://127.0.0.1:8000"
```

> **Production Database Note:** To switch from SQLite to PostgreSQL (e.g., Supabase or Neon), update `provider = "postgresql"` in `frontend/prisma/schema.prisma`, set your PostgreSQL `DATABASE_URL` in your environment, and re-run migrations. Never commit `.env` files or `dev.db`.

---

## API Reference

### FastAPI Backend (`http://127.0.0.1:8000`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns server status, loaded model metadata, symptom/disease counts |
| `GET` | `/symptoms` | Returns normalized symptom vocabulary from the trained model |
| `POST` | `/predict` | Runs deterministic red-flag check + `XGBoost` top-$k$ predictions |

### Next.js API Routes (`http://localhost:3000`)

| Method | Endpoint | Auth Required | Description |
| :--- | :--- | :---: | :--- |
| `POST` | `/api/auth/register` | No | Create user + `PatientProfile` + session cookie |
| `POST` | `/api/auth/login` | No | Verify credentials and start session |
| `POST` | `/api/auth/logout` | No | Revoke DB session and clear cookie |
| `GET` | `/api/auth/me` | Yes | Return current safe user profile (no `passwordHash`) |
| `GET` / `PATCH` | `/api/profile` | Yes | Read or update patient profile fields |
| `GET` | `/api/symptoms` | Yes | Proxy symptom vocabulary from FastAPI |
| `GET` / `POST` | `/api/checks` | Yes | List saved checks or run a new prediction & save to DB |

---

## Verification & Testing

```bash
# Backend ML tests
source .venv/bin/activate
python -m pytest -q

# Frontend lint, typecheck & production build
cd frontend
npm run lint
npx tsc --noEmit
npm run build
```

---

## Optional: Local MedGemma Text Generation (Apple Silicon)

With access to Google's gated MedGemma model, authenticate via `hf auth login`, then run once to prepare a local 4-bit MLX copy:

```bash
python -m backend.ml.medgemma --prepare
python -m backend.ml.medgemma "Reply with only the word READY."
```

This standalone development utility does not process images or retrieve documents.

---

## Roadmap

- [ ] **Phase 2:** Clinical guidelines ingestion & hybrid RAG retriever (`Chroma` + BM25 + reranking) in `backend/rag/`
- [ ] **Phase 3:** 5-agent LangGraph state machine (`Triage`, `Prediction`, `RAG`, `Recommendation`, `Safety`) in `backend/agents/` and `backend/graph/`
- [ ] **Streaming UI:** SSE progress updates inside the **Symptom Check** tab
- [ ] **Safety Tests:** Automated workflow tests in `tests/test_workflow.py` (emergency exit, retry caps, prescription blocking)
- [ ] **Exportable Summary:** Printable/PDF visit summary from the **Reports** tab

---

## Security & Safety Notes

- Never commit `.env`, `frontend/.env`, `dev.db`, or private patient datasets.
- Only load trusted `.joblib` model artifacts.
- Keep deterministic red-flag checks active alongside any future LLM reasoning.
