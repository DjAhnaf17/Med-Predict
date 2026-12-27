# Med-Predict

A local research application for exploring symptom classification, evidence retrieval, and doctor–patient workflows. Patients can review model matches, share a saved report with a selected doctor, and read the doctor's response. Developers can trace each step from the browser to the source record.

[Quick start](#quick-start) · [Architecture](#architecture) · [AI Chat setup](#enable-ai-chat) · [Appointments](#appointments) · [API](#api-reference) · [Testing](#testing)

> [!WARNING]
> Use fictional data. Med-Predict has no clinical validation. Its scores are uncalibrated, its phrase rules can miss emergencies, and a matching quotation only verifies wording. Do not use this demo to diagnose, prescribe, or make emergency decisions.

## Architecture

The [Vercel inference service](deployment/README.md) uses live retrieval over precomputed MiniLM vectors and cached MedGemma selections. The diagram below shows the full local runtime.

[![Isometric flow map showing Next.js, PostgreSQL, FastAPI and the two inference paths](docs/architecture.svg)](docs/architecture.svg)

The **Next.js** server manages accounts, sessions, check history, and appointments through **Prisma and PostgreSQL**. It sends inference requests to **FastAPI**. The two paths share an XGBoost classifier but retrieve different evidence.

| | Symptom Check | AI Chat |
|---|---|---|
| Input | Selected symptoms, severity, optional notes | English messages, editable terms, explicit confirmation |
| Request | `/api/checks` → `/predict` | `/api/agents` → `/agents/stream` |
| Retrieval | BM25 keyword search and optional Chroma vectors, combined with reciprocal rank fusion | MiniLM embeddings and Chroma search restricted to the five classifier candidates |
| Evidence | Sections from [local guidelines](data/raw/guidelines/) | A sentence from the closest disease description |
| Response | JSON with ranked scores, guideline excerpts, a summary, and demo specialists | Newline-delimited JSON with progress events and a final response or abstention |
| Model requirement | Template summary by default. FastAPI accepts `use_medgemma: true` when local weights are ready. | Full evidence selection requires the disease index and local MedGemma. |

### A conversation through LangGraph

Each message starts a new [graph invocation](backend/graph/workflow.py). The browser carries selected symptoms and the pending clarification into the next turn. Only the final confirmed check and its notes enter account history. The transcript stays in the open chat panel.

```mermaid
flowchart TD
    A[Message or confirmation] --> B{Urgent selection or flag?}
    B -->|Yes| C[Stop and display warning]
    B -->|No| D[Extract terms and resolve corrections]
    D --> E{Ready and confirmed?}
    E -->|No| F[Clarify or review symptoms]
    F -->|Next turn| A
    E -->|Yes| G[Rank five candidates with XGBoost]
    G --> H[Retrieve matching CSV records]
    H --> I{Labels aligned?}
    I -->|No| J[Withhold results]
    I -->|Yes| K[MedGemma selects a sentence]
    K --> L{Source and excerpt match?}
    L -->|No| J
    L -->|Yes| M[Return ranked matches and cited excerpt]
```

## Quick start

The basic demo runs without the disease CSVs, a GPU, or paid API keys. It includes the dashboard, a synthetic classifier, and the checked-in [guideline corpus](data/processed/rag_chunks.json). For the full dataset and conversational evidence selection, continue to [Enable AI Chat](#enable-ai-chat).

Use **Python 3.12**, **Node.js with npm** (tested locally with Node 26), and Git. The commands below use a POSIX shell. Run setup in a new checkout to avoid replacing an existing environment file or trained classifier.

### 1. Start the Python service

```bash
git clone https://github.com/DjAhnaf17/Med-Predict.git
cd Med-Predict
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
python backend/ml/train_model.py
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

With no CSV in `data/raw/`, training creates 30 synthetic rows across six labels. Open [the health endpoint](http://127.0.0.1:8000/health) and check for `"model_loaded": true` and `"synthetic_model": true`. A missing classifier returns a JSON status of `degraded`.

### 2. Start Next.js

Open a second terminal at the repository root. This setup creates the frontend environment file only if it is missing and generates a local session secret without printing it.

```bash
cd frontend
npm ci
node <<'NODE'
const fs = require("node:fs")
const { randomBytes } = require("node:crypto")
if (!fs.existsSync(".env")) {
  const template = fs.readFileSync(".env.example", "utf8")
  const secret = randomBytes(32).toString("hex")
  const config = template.replace(/^AUTH_SECRET=.*$/m, "AUTH_SECRET=" + secret)
  fs.writeFileSync(".env", config, { flag: "wx", mode: 0o600 })
}
NODE
npx prisma generate
# Configure DATABASE_URL and DIRECT_URL in frontend/.env before continuing.
# For a new, empty PostgreSQL database only
npx prisma db execute --schema prisma/schema.prisma --file prisma/postgres/baseline.sql
npx prisma db execute --schema prisma/schema.prisma --file prisma/postgres/phase1.sql
npx prisma db execute --schema prisma/schema.prisma --file prisma/postgres/phase2.sql
npm run dev -- --hostname 127.0.0.1
```

If you already have `frontend/.env`, replace the example `AUTH_SECRET` with a unique random value. Keep the same hostname throughout a browser session.

### 3. Try one check

1. [Register a fictional patient](http://127.0.0.1:3000/register), sign in with the password and email code, then open **Dashboard → Symptom Check**.
2. Select **itching** and **skin rash**, then run the check.
3. Open **Reports** to inspect the saved result and print view.

For a direct backend smoke test, run this in another terminal.

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"symptoms":["itching","skin rash"],"top_k":3}'
```

This call exercises inference only. The authenticated Next.js route handles saving reports.

## Enable AI Chat

The full local path uses **Apple silicon**, **MLX-LM**, and the text portion of [MedGemma 1.5 4B IT](https://huggingface.co/google/medgemma-1.5-4b-it). Allow space for roughly 8.6 GB of original weights, a 2.1 GiB converted copy, and the embedding model. The repository excludes weights, local databases, and source CSVs.

### Prepare the data

Download the [Disease Symptom Prediction dataset](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset) and review its terms before use. Keep the filenames and case shown below.

| Local path | Purpose |
|---|---|
| `data/raw/dataset.csv` | Disease labels and numbered symptom columns |
| `data/reference/symptom_Description.csv` | Source sentences for the chat response |
| `data/reference/symptom_precaution.csv` | Reference metadata |
| `data/reference/Symptom-severity.csv` | Symptom weights for inspection |

The sample archive used during development contained 4,920 rows, 41 disease labels and 131 symptoms, but only **304 distinct symptom combinations**. Keep repeated combinations together when designing evaluation splits. Successful retrieval tests do not establish diagnostic accuracy.

### Train, index, and convert

Stop FastAPI first. Run these commands from the repository root with the virtual environment active. Training replaces `models/xgb_disease_model.joblib`. Run the MedGemma preparation step once after accepting the model terms and obtaining access.

```bash
source .venv/bin/activate
python backend/ml/train_model.py data/raw/dataset.csv
python -m backend.rag.embeddings
python -m backend.rag.disease_index
hf auth login
python -m backend.ml.medgemma --prepare
```

The classifier also accepts a quoted symptom list or binary symptom columns, but the [CSV index builder](backend/rag/disease_index.py) expects the four-file layout above. Keep its disease labels aligned with the trained model.

Verify the cached models and restart FastAPI.

```bash
HF_HUB_OFFLINE=1 python -m backend.rag.pipeline itching "skin rash" "nodal skin eruptions"
HF_HUB_OFFLINE=1 python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In **AI Chat**, try “My head is pounding” and review the suggested term. Add “also nausea” or correct the selection with “remove nausea”. Confirm at least two terms to request evidence. The model may abstain. The two-term threshold is a demo heuristic.

<details>
<summary>Index maintenance and standalone tools</summary>

| Command from the repository root | Effect |
|---|---|
| `python -m backend.rag.ingest` | Rebuilds the guideline corpus and attempts to recreate the Chroma collection under `data/processed/chroma/`. Accepts Markdown, text and PDF files. BM25 remains available if dense indexing fails. |
| `python -m backend.rag.disease_index` | Refreshes the separate CSV collection under `data/chroma_db/` after reference changes. |
| `python -m backend.ml.medgemma "Reply with only READY."` | Runs the converted text model directly. |
| `python -m streamlit run rag_demo.py --server.address 127.0.0.1` | Opens the standalone [evidence explorer](http://127.0.0.1:8501) with sample queries. |

Restart the Python process after replacing cached models or indexes. The Hugging Face offline flag applies to Hub downloads. Chroma's guideline embedder has its own cache.

</details>

## Appointments

[Phase 2 digital consultations](docs/phase-2.md) adds WebRTC video, private doctor notes and approved demo prescriptions with downloadable PDFs and QR reference checks. [Preview the workspace](docs/phase2-consultation.png).

See the [Phase 1 tracker, API and migration guide](docs/phase-1.md). Existing PostgreSQL databases need only the reviewed delta. The historical SQLite migrations are incompatible with PostgreSQL.

Patients and doctors share the [dashboard layout](frontend/src/components/DashboardClient.tsx). The [appointments API](frontend/src/app/api/appointments/route.ts) scopes requests by the authenticated account. Demo directory bookings under `/api/bookings` are separate from doctor appointments and never grant report access.

```mermaid
sequenceDiagram
    actor P as Patient
    participant A as Next.js and PostgreSQL
    actor D as Assigned doctor
    P->>A: Request a published slot
    opt Patient consents to sharing one saved report
        P->>A: Attach own report
    end
    D->>A: Review assigned requests
    alt Accept
        D->>A: Reserve slot
        D->>A: Send recommendation and complete visit
        P->>A: Refresh appointments
        A-->>P: Show doctor's recommendation
    else Decline or patient cancels
        A->>A: Close request and unlink report
    end
```

1. Register a separate fictional account for the doctor. Public registration creates a patient account.
2. An administrator can assign the **DOCTOR** role and specialty. For local setup, a trusted operator can run the following from `frontend/` with a registered, unused account.

   ```bash
   node scripts/approve-doctor.mjs doctor@example.invalid "General Medicine"
   ```

3. Use a separate browser session for [doctor sign-in](http://127.0.0.1:3000/doctor/login). Submit credentials in **Appointments**. An administrator reviews the document reference in **Doctor verification**. Once verified, publish slots under **Availability**. In the patient session, open **Appointments**, select the doctor, choose a time and optionally attach a report.
4. The selected doctor can see the report as soon as it is shared. Accepting a request declines competing pending requests for that slot. An accepted visit opens a private message thread. Completing the visit makes the thread read-only. Use the bell to review updates.

The [admin panel](http://127.0.0.1:3000/admin) manages accounts, reports, and demo bookings. Review the [admin bootstrap script](frontend/scripts/create-admin.mjs) before granting administrator access. Administrators can view saved reports.

## Sign-in behavior

Opening `/`, `/login` or `/doctor/login` shows the password form even if a dashboard is already open. Registration creates no session. Successful password and email code verification sets a browser session cookie with a 24-hour server limit. Existing sessions keep their original expiry. Direct dashboard access accepts an active session. Opening a login link does not lock other tabs. Use **Logout** before leaving a shared device. Signing in to another account replaces the browser cookie for all tabs, so use separate browser profiles for different accounts.

For the [browser login tests](frontend/tests/login.mjs), follow the [disposable database setup](docs/phase-1.md#repeatable-test-setup). Install smtp-server alongside playwright-core in the temporary tools directory. Start the local production build with SMTP_HOST=127.0.0.1, SMTP_PORT=35982, SMTP_USER=test@example.invalid, SMTP_PASS=local-test and SMTP_FROM=test@example.invalid. Run `MED_TEST_DB=disposable node tests/login.mjs` from frontend/ with the test database URL and NODE_PATH set. The script captures synthetic mail on loopback.

## Configuration

| File | Variables | Use |
|---|---|---|
| [Frontend example](frontend/.env.example) | `DATABASE_URL`, `DIRECT_URL`, `AUTH_SECRET`, `BACKEND_API_URL` | PostgreSQL, signed sessions, server-side FastAPI URL |
| Frontend | `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM` | Required for production sign-in codes and opt-in email alerts |
| [Backend example](.env.example) | `MEDGEMMA_MODEL_ID`, `MAX_TRIAGE_RETRIES` | Model repository and conversational retry limit |
| Backend | `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `MODEL_REASONING`, `MODEL_FAST`, `MAX_RAG_RETRIES`, `MAX_SAFETY_RETRIES` | Additional settings loaded by [config.py](backend/config.py). The documented local path requires no paid API key. |

> [!IMPORTANT]
> Keep FastAPI on loopback. Its direct endpoints do not require a Next.js session. Without SMTP credentials, development sign-in exposes a local OTP preview. Keep secrets, patient data, generated indexes and session databases out of commits. Load only trusted Joblib artifacts.

## API reference

[FastAPI interactive docs](http://127.0.0.1:8000/docs) · [Python routes](backend/main.py) · [Next.js route handlers](frontend/src/app/api)

| Method and path | Purpose |
|---|---|
| `GET /health` · `GET /symptoms` | Inspect the classifier and its vocabulary |
| `GET /doctors?disease=migraine` | Query the fictional specialist directory |
| `GET /rag/search?q=migraine&top_k=3` | Search the guideline corpus |
| `POST /predict` | Run a structured symptom check |
| `POST /agents/stream` | Stream graph events as `application/x-ndjson` |

The browser calls Next.js under `/api`. [Authentication](frontend/src/app/api/auth) handles registration, password and OTP verification, session lookup and logout. [Checks](frontend/src/app/api/checks/route.ts) and [agents](frontend/src/app/api/agents/route.ts) persist account history. [Appointments](frontend/src/app/api/appointments/route.ts) supports `GET`, `POST` and `PATCH` for listing, requesting and updating visits.

## Testing

Run the first command with the synthetic classifier. The full suite includes checks for the reference dataset, disease-to-specialist mappings and local index. It does not measure clinical performance.

```bash
python -m pytest -q tests/test_ml.py tests/test_agents.py
python -m pytest -q
```

Run frontend checks from `frontend/`. The production build may need network access for fonts.

```bash
npm run lint
npx tsc --noEmit
npm run build
```

### Troubleshooting

| Symptom | Where to look |
|---|---|
| Health returns `degraded` | Train the classifier, then restart FastAPI. |
| Chat reports missing labels | Train and index from the same dataset. The synthetic classifier cannot substitute for the CSV index. |
| Conversion refuses to overwrite an existing directory | Check the existing model with the standalone prompt before preparing another copy. |
| No bookable doctors | Verify the doctor and publish future slots. The sample directory contains fictional listings. |
| No login code | Check the local development preview or the SMTP configuration. |

## Code map

| Area | Entry points |
|---|---|
| Web UI | [App Router](frontend/src/app) · [Dashboard components](frontend/src/components) |
| Identity and persistence | [Session helpers](frontend/src/lib/auth.ts) · [Prisma schema](frontend/prisma/schema.prisma) · [Migrations](frontend/prisma/migrations) |
| Classification | [Training](backend/ml/train_model.py) · [Prediction](backend/ml/ml_tool.py) |
| Conversation | [Intake](backend/agents/conversation.py) · [LangGraph workflow](backend/graph/workflow.py) · [Streaming API](backend/graph/api.py) |
| Retrieval | [Guideline search](backend/rag/retriever.py) · [Disease index](backend/rag/disease_index.py) · [Source selection](backend/rag/pipeline.py) |
| Verification | [Tests](tests) · [Standalone demo](rag_demo.py) |

## Patient diet assistant

Open **AI Chat → Diet assistant** with a patient account. Confirm that general adult meal suggestions are appropriate, choose dietary preferences and ingredients to skip, then try “Plan my day”, “Swap lunch” or “Shopping list”. Preferences and meal requests stay in the current browser session. Leaving the panel resets the plan.

The [meal planner](frontend/src/lib/diet.ts) uses a local TF-IDF nearest-neighbor intent classifier, a fixed recipe collection and explicit filters. It has no generative model or calorie calculation. It pauses suggestions for profiles listing allergies, medical conditions or an age below 18. Use professional review for individual medical diets. Ingredient filters cannot address cross-contact. General references include [WHO healthy diet guidance](https://www.who.int/news-room/fact-sheets/detail/healthy-diet) and [FDA food allergy information](https://www.fda.gov/food/food-labeling-nutrition/food-allergies).

Run `node --test tests/diet.mjs` from frontend/ using Node 26. The care browser suite exercises the mobile meal planner. Set the optional server variable `DOCTOR_AVATAR_ID` to a single account ID to display the labeled fictional Gemini illustration in place of initials. The image grants no verification or clinical access.
