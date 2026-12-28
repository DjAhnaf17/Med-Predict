# Med-Predict design review

These screenshots show a local production build with synthetic records. The account names, appointment times and dashboard counts are test data.

[Homepage](homepage.webp) · [Patient dashboard](patient.webp) · [Mobile dashboard](mobile.webp) · [AI chat](assistant.webp) · [Symptom check](symptoms.webp) · [Meal planner](meals.webp) · [Mobile meal planner](meals-mobile.webp) · [Doctor dashboard](doctor.webp) · [Admin overview](admin.webp) · [Dark theme](dark.webp)

![Homepage preview](homepage.webp)

## Account access

The [design prompt](auth-prompt.md) covers the four entry screens. Switch between **Patient** and **Doctor** to stay on the same task. The theme switch follows the dashboard preference. Small screens put the form first.

| Portal | Sign in | Register |
| --- | --- | --- |
| Patient | [Desktop](auth-patient-login.webp) · [Mobile](auth-patient-login-mobile.webp) | [Desktop](auth-patient-register.webp) · [Mobile](auth-patient-register-mobile.webp) |
| Doctor | [Desktop](auth-doctor-login.webp) · [Mobile](auth-doctor-login-mobile.webp) | [Desktop](auth-doctor-register.webp) · [Mobile](auth-doctor-register-mobile.webp) |

Both roles activate by email before signing in with a password and one-time email code. New doctors enter a specialty during registration, then submit their licensing authority, registration number and professional document reference in **Appointments**. An administrator must approve these credentials before the doctor appears in the booking directory or can publish availability.

## Patient journey

1. Open **AI Chat** to explore a symptom, select **Diet assistant** for quick ideas or enter “7-day food chart” for the guided planner.
2. Open **Personal Diet** to go directly to the three-step profile. The calendar treats Monday as Day 1. Swaps exchange two meals of the same type within the reviewed menu. The photos illustrate food categories. The written servings describe the example menu.
3. Select **Print or save PDF** to open the browser print dialog. The weekly table and guidance print without the profile, chat or portal navigation.
4. Open **Symptom Check** to filter by body region or search the full list. Review symptoms and notes before saving. The region filter is a navigation aid and cannot identify a diagnosis.
5. Open **Appointments** to choose a published time. Review selections before sending. Sharing a saved report also requires consent. Requests remain pending until a doctor accepts.

![Daily meal cards](meals.webp)

## Privacy and scope

The theme preference persists in local storage. New diet answers and meal swaps stay in memory while the planner is open. The dashboard links to the planner without retaining a private meal plan between visits. The doctor directory groups patients using only the clinician’s authorized visits. No additional patient profile fields are shared.

## Verification

The browser checks use disposable PostgreSQL, synthetic accounts, a local FastAPI service, a local Next.js production build and test email delivery. Never run these fixtures against production.

- `frontend/tests/responsive.mjs` checks 360, 390, 430, 768, 1024, 1440 and 1920 pixel widths on the public, patient, doctor and admin entry screens. The care suite loads it when `CARE_RESPONSIVE=1`. Set `CARE_SCREENSHOTS` to an existing private test directory to capture the screens. Set `CARE_AXE=1` with axe-core available to check WCAG A and AA rules. Automated checks cover a subset of accessibility requirements.
- `frontend/tests/care-browser.mjs` covers meal planning, profile safeguards, chat lookups, booking consent and messaging. `frontend/tests/consult.mjs` covers video and prescription verification.
- `frontend/tests/login.mjs` exercises email activation, password and email-code login, active tabs and session behavior with a local SMTP server.

One local Chrome sample of the homepage measured largest contentful paint at 1.79 s on a 1440px viewport and 2.41 s on a 390px viewport. Observed layout shift was zero in both runs. These samples used reduced motion and blocked external requests. They do not establish field Core Web Vitals, device performance or a production INP percentile.
