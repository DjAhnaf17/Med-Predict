<div align="center">

<img src="frontend/public/med-predict-logo.jpg" alt="Med-Predict Logo" width="84" height="84" style="border-radius: 20px;" />

# Med-Predict

**AI-assisted symptom triage, multimodal report scanning, tamper-evident signed prescriptions, and clinical operations — built for Patients, Doctors, and Administrators.**

[![Next.js 16](https://img.shields.io/badge/Next.js-16.5-0f2544?style=flat-square&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python_3.12-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/Supabase-PostgreSQL_%2B_RLS-3ecf8e?style=flat-square&logo=supabase&logoColor=white)](https://supabase.com/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost_%2841_Diseases%29-1246c8?style=flat-square)](https://xgboost.readthedocs.io/)
[![Gemini](https://img.shields.io/badge/AI-Gemini_2.5_Flash-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Three.js](https://img.shields.io/badge/3D-Three.js_%2B_GSAP_%2B_Anime.js-22d3ee?style=flat-square)](https://threejs.org/)

[Features](#feature-highlights) · [Architecture](#architecture) · [Interactive Landing](#public-homepage) · [Quick Start](#quick-start) · [Deployment](#deployment) · [API Reference](#api-reference) · [Security](#security--privacy)

</div>

---

> [!WARNING]
> **Academic & Research Demo Notice:** Med-Predict is built for educational demonstration and engineering showcase only. It has no clinical validation, its scores are uncalibrated, and demo Chennai specialist profiles are fictional. Do **not** use this platform to diagnose, prescribe, or make emergency medical decisions. Always consult a licensed physician.

---

## Feature Highlights

Med-Predict connects a **futuristic 3D public showcase**, an **AI-powered patient workspace**, a **human-in-the-loop doctor consultation suite**, and an **admin clinical operations command center** on a single zero-compromise stack.

### 1. For Patients
| Feature | What It Does |
|---|---|
| **Symptom Check (41 Diseases · 131 Symptoms)** | Ranked XGBoost probability estimates with red-flag safety escalation, plain-language guidance, and saved check history. |
| **AI Chat (LangGraph + RAG)** | Conversational symptom extraction with clarification turns, term editing, explicit confirmation, and grounded evidence citations (supports local **MedGemma 1.5 4B MLX** on Apple Silicon). |
| **Lab Report & Prescription Vision Scanner** | Drag-and-drop **Gemini 2.5 Flash** multimodal scanner (JPG/PNG/WebP/PDF, max 4 MB). Highlights out-of-range markers with visual bars, explains medicines, lists questions for your doctor, and **never stores raw files**. |
| **Personal Diet Assistant** | In AI Chat, enter “7-day food chart”, review your details, then ask “Day 3 lunch” for a serving from the menu. Choose South Indian, North Indian or general dishes and a vegetarian, vegan, eggetarian or non-vegetarian pattern. |
| **Appointment assistant** | Enter “Find a doctor” for verified clinicians and published times. Review the request before sending it. Sharing a report also requires a separate consent checkbox. |
| **Chennai Specialists Directory & Interactive Map** | Instant cached search across **11 Chennai demo specialists** with AI-generated portraits, `Demo` transparency badges, and an interactive **Leaflet / OpenStreetMap** map. |
| **Reports: Print PDF & Email PDF** | Save, inspect, print, or email any symptom check report directly as a formatted A4 PDF via **Gmail SMTP** with zero third-party fees. |
| **Video Consultations & Messaging** | Book published slots with verified doctors, attach a saved symptom report with consent, join **WebRTC video visits**, chat privately, and receive signed prescriptions. |

### 2. For Doctors
| Feature | What It Does |
|---|---|
| **Dedicated Doctor Portal (`/doctor`)** | Registration at `/doctor/register`, sign-in at `/doctor/login`, credential review and appointment availability. |
| **10-Second AI Pre-Visit Brief** | Summarizes anonymized patient demographics (age/sex only), allergies, chronic conditions, recent checks, and suggested history questions inside every accepted consultation. |
| **One-Click SOAP Note Drafter** | Converts rough notes or intake context into an editable **SOAP** note (`Subjective / Objective / Assessment / Plan`) with optional ICD-10 review hints — strictly **human-in-the-loop**. |
| **WebRTC Video Visits & Versioned Notes** | Built-in live consultation room plus private, append-only versioned clinical notes visible only to the issuing doctor. |
| **Tamper-Evident Signed Prescriptions** | Every issued prescription receives a serial (`MPX-YYYY-...`), 90-day expiry, canonical **SHA-256 content hash**, **HMAC-SHA256 server signature**, and **embedded QR code**. |
| **PDF Download, Email PDF, WhatsApp & Revoke** | Download A4 PDF with QR, email the signed PDF directly via Gmail SMTP, send privacy-safe **Meta WhatsApp Cloud API** alerts (with instant zero-cost `wa.me` fallback), or **revoke** immediately with audit logging. |

### 3. For Administrators (`/admin`)
| Feature | What It Does |
|---|---|
| **AI “Ask Your Data” Copilot** | Natural-language queries over strictly **zero-PII aggregate metrics** powered by Gemini 2.5 Flash (with deterministic local analytics fallback) + instant visual bar breakdowns. |
| **Chennai Outbreak & Cluster Radar** | Interactive Leaflet hotspot map combining recorded booking areas with anonymized 14-day symptom check density (normal / watch / surge markers, labeled demo projection). |
| **Patient 360° Management** | Smart filters (`All`, `Emergency History`, `Unverified Email`, `Has Allergies`, `Follow-up Needed`) + slide-over **360° Patient Drawer** showing full timeline, signed Rx links, active session count, **Force Sign Out**, **Resend Activation OTP**, **Mark Verified**, and **Suspend / Restore**. |
| **Doctor Management Suite** | Dedicated **Doctors** tab with KPI strip, specialty/status filters, **Onboard New Doctor** modal (auto-emails Gmail activation OTP), credential lifecycle (`PENDING` / `VERIFIED` / `REJECTED` / `SUSPENDED` with required reasons), workload stats, and live schedule viewer. |
| **Atomic Appointment Reassignment** | Move upcoming visits to another verified doctor with automatic **conflict/overlap checks**, audit logging, and `Notice` alerts sent to both doctors and the patient. |
| **Reports, Bookings, CSV Export & Audit Log** | Edit/delete reports, manage specialist bookings, export CSVs, and track every privileged action inside `AdminAuditLog`. |

### Public homepage

The homepage introduces the care tools with an original glass heart illustration, an animated ECG trace and separate patient and doctor sign-in links. Visitors can try the labeled symptom example, switch between role previews and explore the prescription verification demo. The page respects reduced-motion preferences.

The same design continues through [patient and doctor sign-in and registration](docs/phase4/README.md#account-access). Patients start at `/login` or `/register`. Doctors start at `/doctor/login` or `/doctor/register`.

### Dashboard and mobile app

Preview the [desktop dashboard](docs/responsive/dashboard-desktop.png), [phone dashboard](docs/responsive/dashboard-mobile.png) and [mobile menu](docs/responsive/dashboard-menu.png) with simulated records.

Choose **7D**, **30D** or **90D** to explore activity by local calendar date. Select a bar to see the severity breakdown for that day or group of days. Select a severity to filter the bars. **Reset** clears both selections. Patients see their latest 50 saved checks. Doctors see reports shared with them, counted per appointment by the original check date. The charts summarize recorded activity only.

On a phone, use **More** to open the full navigation menu. Choose **Install app** there, in the desktop sidebar or in the homepage footer. On iPhone or iPad, use Safari’s **Share → Add to Home Screen**. Installation requires a supported browser and HTTPS or localhost. In production, a service worker supplies a connection screen with a retry link when page navigation fails. It does not cache records or API responses. Sign-in and care features require a connection.

### Sam and weekly meal tracking

In the patient dashboard, select the **Sam** button in the header to chat or open symptom checks, meal planning, lab scanning, appointments and prescriptions. Minimize to resume the panel conversation. The close button clears the panel conversation. Full-page AI Chat and Personal Diet use the existing assistant in their own workspace.

Open **Sam → Talk to AI** or **AI Chat** and choose English, Hindi, Urdu or Tamil. **Preview** plays a sample without opening the microphone. **Talk** keeps listening across phrases in supported browsers. Tap **Stop** to finish dictation. Extended silence may end a session. Review it before sending. **Speak replies** is optional. **Replay** reads the last reply in the selected language. Minimizing Sam stops playback and listening.

Use fictional examples. Browser speech recognition may process audio remotely. Translation and speech use Gemini through the signed-in `/api/sam` route and require a server-side `GEMINI_API_KEY` or `GOOGLE_API_KEY`. Forms and detailed reports remain in English.

In **Personal Diet**, generate a weekly menu to log meals and water by day, mark favorite meals and download a shopping checklist. Changing household servings scales the checklist only. Logs and favorites last for the open plan. [See the Phase 5 previews and limitations](docs/phase5/README.md).

### Portal design

[Open the desktop and mobile design review](docs/phase4/README.md) for screenshots and verification notes.

The portals share Inter and Manrope typography, light and dark themes, a collapsible desktop sidebar and mobile bottom navigation. The palette, motion settings and print rules live in `frontend/src/app/clinical.css`.

- **Patient** — review upcoming visits, explore symptoms by body area, search reports and plan meals.
- **Doctor** — find visits by patient, filter requests and review shared information during a consultation.
- **Admin** — review access requests, urgent flags, patient records and aggregate trends.

### How the patient assistant works

The browser routes short English requests. Symptom questions use the existing streaming analysis service. Meal planning uses local rules and a fixed recipe list. The seven-day form reads saved profile details and keeps additional answers in memory while the form is open. Chat text does not update the form.

The chart offers example servings for adults, with guidance for type 2 diabetes, hypertension, high cholesterol and lactose intolerance. It checks metformin and amlodipine by name. Food allergies, other medicines, prescribed restrictions and unsupported conditions pause the chart for professional review. Measurements and lab results are for discussion with a clinician. The planner does not calculate energy needs, dose medication or interpret lab values.

## Architecture

[![Isometric flow map showing Next.js, PostgreSQL, FastAPI and the two inference paths](docs/architecture.svg)](docs/architecture.svg)

| Layer | Stack |
|---|---|
| **Frontend & BFF API** | Next.js 16.5 (App Router, Turbopack, Cache Components), React 19, TypeScript, Tailwind CSS v4 |
| **Motion & 3D** | Three.js, GSAP + `@gsap/react` + `ScrollTrigger`, Anime.js v5, Lenis |
| **Database & Auth** | Supabase PostgreSQL (Mumbai `ap-south-1`, **RLS enabled on all tables**), Prisma ORM v6, bcryptjs (cost 12), HTTP-only DB sessions |
| **ML & RAG Backend** | FastAPI (Python 3.12), XGBoost (`4,920` rows · `41` diseases · `131` symptoms), BM25 + ChromaDB, LangGraph, optional local **MedGemma 1.5 4B MLX** |
| **Multimodal AI** | Google **Gemini 2.5 Flash** REST API with server-side PII redaction |
| **PDF, QR & Messaging** | `pdf-lib`, `qrcode`, `nodemailer` (Gmail SMTP), Meta WhatsApp Cloud API (+ `wa.me` fallback) |
| **Maps & Visualization** | Leaflet + OpenStreetMap tiles, custom inline SVG gauges/charts |

### End-to-End Inference Flow

```mermaid
flowchart TD
    A[Patient input or message] --> B{Red-flag / urgent check?}
    B -->|Yes| C[Stop & show emergency escalation banner]
    B -->|No| D[Normalize symptoms / LangGraph confirmation]
    D --> E[XGBoost Classifier - 41 Diseases / 131 Symptoms]
    E --> F[Hybrid RAG Retrieval - BM25 / Chroma]
    F --> G[Grounded Summary + Chennai Specialists]
    G --> H[Save Report / Print or Email A4 PDF]
    H --> I[Optional Video Visit + Signed HMAC-SHA256 Rx]
```

---

## Security & Privacy

- **Email activation and sign-in** — Patients and doctors activate their accounts through an email link. Each sign-in requires a password and a fresh six-digit email code. Doctors submit professional credentials under Appointments for separate approval.
- **Tamper-Evident Prescriptions:** Canonical SHA-256 hashing + HMAC-SHA256 server signatures verified with constant-time comparison (`crypto.timingSafeEqual`). Public QR scans at `/verify-prescription` show **only** status, serial, issuing doctor registration, masked patient initials, and medication count — never full clinical details.
- **Database Protection:** Row Level Security (**RLS**) enabled across every table in Supabase PostgreSQL. Sensitive actions require strict server-side role verification (`PATIENT` / `DOCTOR` / `ADMIN`), rate limiting, and Zod validation.
- **AI Privacy Guardrails:** Free-text inputs sent to Gemini pass through `redactPii()` (stripping emails, URLs, phone numbers, and ID patterns). Lab Scanner uploads are processed strictly in memory and never saved to disk or database. Admin Copilot receives **aggregated zero-PII counts only**.
- **Webhook Integrity:** Meta WhatsApp Cloud API webhooks enforce `X-Hub-Signature-256` HMAC verification.

---

## Quick Start

### Prerequisites
- **Python 3.12**
- **Node.js 20+** with `npm`
- **PostgreSQL** database (e.g., free [Supabase](https://supabase.com/) project)
- Optional: Gmail App Password (real OTP & PDF emails) and Gemini API key (free tier from Google AI Studio)

### 1. Start the FastAPI ML Backend

```bash
git clone https://github.com/DjAhnaf17/Med-Predict.git
cd Med-Predict
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env

# Train the real 41-disease / 131-symptom XGBoost model
python backend/ml/train_model.py data/raw/dataset.csv

# Start FastAPI
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/health` to confirm `"model_loaded": true`.

### 2. Start the Next.js Frontend

Open a second terminal:

```bash
cd frontend
npm ci
cp -n .env.example .env
# Fill DATABASE_URL, DIRECT_URL, AUTH_SECRET, BACKEND_API_URL (and optional SMTP / GEMINI_API_KEY)
npx prisma generate
npx prisma db push
npm run dev -- --hostname 127.0.0.1
```

Visit `http://127.0.0.1:3000`.

### 3. Optional: Enable Local MedGemma AI Chat (Apple Silicon)

For fully local evidence selection using [MedGemma 1.5 4B IT](https://huggingface.co/google/medgemma-1.5-4b-it) and MLX Metal:

```bash
source .venv/bin/activate
python -m backend.rag.embeddings
python -m backend.rag.disease_index
hf auth login
python -m backend.ml.medgemma --prepare
```

---

## Environment Variables

> [!IMPORTANT]
> Never commit `.env` or `frontend/.env` files. Add production variables directly in **Vercel** and **Render** dashboards.

| Location | Variable | Required | Purpose |
|---|---|---|---|
| `frontend/.env` | `DATABASE_URL` / `DIRECT_URL` | Yes | Supabase PostgreSQL pooled & direct URLs |
| `frontend/.env` | `AUTH_SECRET` | Yes | Random secret for session security |
| `frontend/.env` | `BACKEND_API_URL` | Yes | FastAPI URL (e.g., Render URL or `http://127.0.0.1:8000`) |
| `frontend/.env` | `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM` | Prod | Gmail SMTP for OTP codes, activation emails, & PDF attachments |
| `frontend/.env` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | AI | Enables Lab Scanner, Doctor AI Brief/SOAP, & Gemini Admin Copilot |
| `frontend/.env` | `RX_SIGNING_SECRET` | Recommended | Dedicated 32+ char secret for HMAC-SHA256 prescription signatures |
| `frontend/.env` | `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET` | Optional | Live Meta WhatsApp Cloud API delivery (`wa.me` fallback works without these) |
| Root `.env` | `GOOGLE_API_KEY`, `MODEL_FAST`, `MODEL_REASONING`, `MEDGEMMA_MODEL_ID` | Optional | Backend LLM / local MedGemma settings |

---

## Deployment

### Frontend — Vercel
- Root directory: `frontend/`
- Build command: `npm run build` (runs `prisma generate && next build`)
- Add the `frontend/.env` variables listed above in **Vercel → Project Settings → Environment Variables**.

### Backend — Render (`render.yaml`)
- Configured to train the real **41-disease / 131-symptom** model directly on Linux during build (`data/raw/dataset.csv` is tracked in git to avoid macOS/Linux pickle mismatches):
  ```bash
  pip install -r requirements-deploy.txt && python backend/ml/train_model.py data/raw/dataset.csv
  ```
- Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Health check path: `/health`

### Database — Supabase (Mumbai `ap-south-1`)
- All public tables run with **Row Level Security (RLS)** enabled.

---

## API Reference

### FastAPI Backend ([`backend/main.py`](backend/main.py))
| Method & Path | Purpose |
|---|---|
| `GET /health` · `GET /symptoms` | Model health status & symptom vocabulary |
| `GET /doctors?disease=<name>` | Cached fictional Chennai specialist directory |
| `GET /rag/search?q=<query>&top_k=3` | Hybrid BM25 / Chroma guideline search |
| `POST /predict` | Ranked 41-disease XGBoost prediction + red-flag check |
| `POST /agents/stream` | Streaming LangGraph NDJSON events |

### Next.js App API ([`frontend/src/app/api`](frontend/src/app/api))
| Area | Key Endpoints |
|---|---|
| **Auth & OTP** | `/api/auth/register`, `/api/auth/login`, `/api/auth/otp/verify`, `/api/auth/otp/resend`, `/api/auth/logout`, `/api/auth/me` |
| **Patient & AI** | `/api/checks`, `/api/agents`, `/api/patient/scan-report`, `/api/reports/[id]/email`, `/api/profile`, `/api/doctors`, `/api/bookings` |
| **Consultations & Rx** | `/api/appointments`, `/api/slots`, `/api/messages`, `/api/video`, `/api/consult`, `/api/consult/ai-assist`, `/api/prescriptions/email`, `/api/prescriptions/revoke`, `/api/prescriptions/whatsapp`, `/api/verify-prescription`, `/api/webhooks/whatsapp` |
| **Admin Command Center** | `/api/admin/patients`, `/api/admin/patients/[id]/details`, `/api/admin/patients/[id]/actions`, `/api/admin/doctors`, `/api/admin/doctors/[id]`, `/api/admin/doctors/[id]/schedule`, `/api/admin/appointments/reassign`, `/api/admin/copilot`, `/api/admin/outbreaks`, `/api/admin/reports/[id]`, `/api/admin/bookings/[id]`, `/api/admin/export` |

---

## Testing & Verification

```bash
# Backend unit tests
python -m pytest -q tests/test_ml.py tests/test_agents.py

# Frontend quality gates
node --test frontend/tests/check-activity.test.mjs frontend/tests/assistant.mjs frontend/tests/weekly-diet.mjs frontend/tests/diet.mjs
npm --prefix frontend run lint
./frontend/node_modules/.bin/tsc -p frontend/tsconfig.json --noEmit
npm --prefix frontend run build
```

---

## Additional Docs

- [Responsive layout review and screenshots](docs/responsive/README.md)
- [Architecture Diagram (`docs/architecture.svg`)](docs/architecture.svg)
- [Portal Design Review (`docs/phase4/README.md`)](docs/phase4/README.md)
- [Sam & Weekly Meal Tracking (`docs/phase5/README.md`)](docs/phase5/README.md)

---

<div align="center">

Built by **DJAhnaf17** · Academic Showcase & Research Project

</div>
