# Med-Predict engineering tracker

## Audit and implementation plan · 27 December 2026

The Next.js App Router owns signed cookie sessions, DB session lookup, OTP, profiles, role administration, reports and appointments. The patient and doctor dashboards reuse Appointments. Demo directory bookings are independent. The API already checks report ownership and consent. It permits any future half-hour, trusts the DOCTOR role for access and has no credential state. The dashboard bell links to reports. Appointment changes currently require a manual refresh. Chat with the AI and private messages require distinct endpoints.

The Prisma schema targets PostgreSQL. The old migration history and partial slot indexes target SQLite. Existing PostgreSQL installations need a reviewed delta. Local development must use an isolated database for tests. Prisma uses a shared client. The rate limiter is process-local. OTP verification currently involves a separate read and consume, and missing SMTP can log codes in production. Administrative views expose detailed reports and need narrower access review. Existing sign-in secrets need rotation before public use.

FastAPI provides guideline retrieval, XGBoost scoring and LangGraph turns. Local inference can execute MLX and Chroma. The Vercel service retrieves with precomputed MiniLM vectors and uses cached MedGemma choices. Matching excerpts are not clinical validation. Direct backend endpoints are public. Keep appointment chat separate from these services. Current limitations include unbounded visit lists, no distributed rate limits and no production monitoring of delivery.

1. Add a reviewed PostgreSQL migration and transactional constraints. Fix OTP consumption and production logging.
2. Separate role assignment from credential approval. Require explicit admin review and block clinical access until verified.
3. Publish dated slots with configurable lengths and breaks. Recheck availability and overlapping visits on the server.
4. Bind communications to the authenticated appointment participants. Support read state, typing, history and in-app alerts. Keep message content out of external notifications.
5. Apply Antigravity's design to the existing navigation, verify with synthetic users in disposable PostgreSQL and run builds before release.

## Roadmap

Phase 1 is in progress. [Phase 2](phase-2.md) is implemented locally. Phases 3 through 6 remain pending. They cover video and prescribing, medical documents, copilot and follow-up, languages and accessibility, then inference and production engineering. Do not present cached evidence as real-time generation.

## Implementation status

| Area | Status | Coverage and limits |
|---|---|---|
| Audit and design | Complete | Antigravity supplied the visual specification. The existing navigation, brand and account flows remain in place. |
| PostgreSQL | Tested locally | Baseline and additive migration, overlap constraints, new-table row security, identity change trigger and atomic OTP use. Production migration pending. |
| Doctor verification | Implemented | Registration number, authority and evidence reference, manual admin decision, audit record and revocation. The administrator checks original evidence separately. |
| Availability | Implemented | Dated windows, optional break, 15–60 minute visits and removal of unclaimed times. Leave unavailable dates unpublished. Recurring templates and bulk date removal remain pending. |
| Private messaging | Implemented | Appointment access, history in pages of 50, duplicate send prevention, receipts, typing and unread indicators. The open thread polls every 2.5 seconds. Existing report attachments require patient consent. Arbitrary file transfer is pending secure storage. |
| Alerts | Partially implemented | Bell polls every 15 seconds. The inbox displays the latest 40 updates. Optional generic email and 24-hour reminder worker require scheduling. Real delivery has not been tested. WhatsApp needs an approved integration and opt-in. |
| Validation | Local pass | Production build, Prisma validation, lint, TypeScript, Python tests, isolated migration, role isolation, OTP replay, approval, overlapping slots, report consent, duplicate alerts, chat closure and revocation. Browser checks used Chrome and synthetic users at 390, 1200 and 1360 pixels. |
| Release | Pending | Confirm migration compatibility, existing clinician review, key rotation, scheduler and delivery settings. No production changes applied. |

[Patient booking](phase1-previews/patient.png) · [Doctor schedule](phase1-previews/doctor.png) · [Private messages](phase1-previews/thread.png)

## Access and data flow

The browser sends session cookies to same-origin Next.js handlers. A signed cookie resolves to a current database session and role. The Prisma server connection is the only path used for these workflow records. Keep the database owner connection server-side. Row security is enabled on new tables without direct browser grants. Verify existing table policies separately before exposing a database API.

A doctor role permits a credential submission. It grants no automatic approval. The admin must check the licensing authority and document reference independently before verifying. Changing a doctor's name, role or specialty invalidates the review. Existing doctor accounts must be reviewed before they regain appointment access. Review pending appointments and already shared records during rollout.

Each appointment belongs to one doctor and one patient. Patients can share only their own saved report. Declining or cancelling removes the link. Only participants can use the message route. Accepted visits allow writes, completed visits allow reads, and cancellation or loss of approval blocks access. Message text is stored in PostgreSQL and never sent to FastAPI or included in external email previews. No end-to-end encryption or regulatory certification is claimed. Define retention, backups, access reviews and incident procedures before handling real records.

## API

All paths are relative to the Next.js origin. Send JSON for writes. Timestamps use ISO UTC. Display uses the browser time zone.

| Route | Contract |
|---|---|
| GET /api/credentials | Doctor's own status or admin review queue |
| POST /api/credentials | Doctor submits registration, authority and evidence reference. Admin supplies userId, version from updatedAt, and VERIFIED, REJECTED or REVOKED. |
| GET /api/slots?doctorId=… | Published future times without accepted bookings. Doctor identity comes from the session for self-management. |
| POST /api/slots | Verified doctor publishes times and duration in minutes or sends remove with a slot ID. |
| GET, POST, PATCH /api/appointments | Existing visit lifecycle with doctor verification, published time checks, consent, competing requests and transactional notices |
| POST /api/messages?visit=… | Action read marks visible messages read and accepts a before cursor. Action send expects text up to 2,000 characters and a clientId UUID for retries. Action typing records transient activity. |
| GET, POST /api/notices | Read personal alerts and counts. Submit read with an ID or all, or set emailAlerts to a boolean. |

## Rollout

Work from frontend/. Use a disposable PostgreSQL database for development. Configure DATABASE_URL and DIRECT_URL using the [template](../frontend/.env.example). Review the exact SQL, snapshot existing data and test restoration first. The historical SQLite migration chain must stay separate. A new database needs [baseline.sql](../frontend/prisma/postgres/baseline.sql) followed by [phase1.sql](../frontend/prisma/postgres/phase1.sql). An existing matching PostgreSQL database needs only phase1.sql. Apply once in a transaction through a trusted database owner with btree_gist available. Resolve any existing conflicting visits manually if constraints reject the migration. Never reset a populated database to resolve drift.

Regenerate Prisma Client, build Next.js, and confirm doctor access before opening bookings. Existing Vercel deployments will continue using the previous code until released. No change to the AI service is necessary.

Schedule the following command on a trusted worker every few minutes with DATABASE_URL and SMTP credentials supplied through the environment. Without SMTP the worker can still generate in-app reminders.

```sh
node scripts/process-alerts.mjs
```

The worker claims up to 50 queued emails per run and retries up to five times with increasing delays. Reminder IDs prevent duplicate scheduling. A mail provider accepting a message before a database failure can still cause repeat delivery. Disabling email clears pending retries. Monitor failures and do not send sensitive previews.

## Repeatable test setup

Use a disposable local PostgreSQL instance at 127.0.0.1 port 55781. Set both database variables to that instance in the server and test shells, use a fresh test AUTH_SECRET, and clear both SMTP_USER and SMTP_PASS. Apply baseline.sql, phase1.sql and phase2.sql in order to the empty instance before testing. From frontend/ run the following.

```sh
npx prisma generate
npm run lint
npm run build
npm run start -- --hostname 127.0.0.1 --port 35981
```

In the second shell run the following. The test creates synthetic fixtures, verifies single-use OTPs through the actual verification endpoint and leaves fixtures in the disposable database. Restart the test server when repeating rapidly to clear the per-process OTP rate limiter.

```sh
MED_TEST_DB=disposable node tests/care.mjs
```

For browser checks install playwright-core and jsqr in a temporary npm prefix and use installed Chrome. Set NODE_PATH to that prefix's node_modules directory and CARE_BROWSER=1. Optional CARE_SCREENSHOTS points to an existing output directory. Do not run these checks against the live service.
