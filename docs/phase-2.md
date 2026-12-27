# Digital consultations · Phase 2

**Local implementation and synthetic tests complete. Production rollout pending.**

[View the consultation workspace](phase2-consultation.png) with simulated video. Antigravity supplied the layout specification. The existing appointment card opens a responsive dialog. On desktop the video stage sits beside the doctor's private notes and prescription tabs. Patient accounts see only the approved prescription. Closing the workspace ends the local call and discards unsaved edits.

## Try a synthetic visit

1. Complete the [Phase 1 setup](phase-1.md). Use separate browser profiles for a verified doctor and a patient. Publish a slot and accept the patient's request.
2. Open **Appointments → Consultation** on both sides. Preview the camera and microphone, then select **Start call** as the doctor and **Join call** as the patient. Browser permission and HTTPS or localhost are required.
3. Use mute, camera and screen sharing controls. Sharing replaces the outgoing camera video until stopped. Calls have no built-in recording. Either participant can end the session. For a dropped connection the doctor can start another call.
4. Save a private note and inspect earlier versions. After the scheduled start, enter a fictional prescription, review it and confirm approval. Patients can check for updates and download the approved demo PDF. Completed visits remain accessible through **Visit records**.

## Architecture and safeguards

| Endpoint | Behavior |
|---|---|
| GET /api/video?visit=ID | Current call for the verified participant pair. With join=1, returns optional ICE configuration. With connected=1, omits session descriptions. |
| POST /api/video?visit=ID | Doctor starts with a WebRTC offer. Patient answers once. Either participant ends by call ID. Only accepted visits within the time window are eligible. |
| GET /api/consult?visit=ID | Patient reads their issued copy. Assigned verified doctor also reads the latest note or a specific version via version=N. |
| POST /api/consult?visit=ID | Doctor saves a revision against its prior version or explicitly approves one prescription. Conflicts return HTTP 409. Audit entries exclude note contents. |
| POST /api/verify-prescription | Public lookup accepts the opaque code and returns only a truncated reference and timestamp. The QR URL uses a fragment to keep the code out of the initial page request. |

Access opens 10 minutes before the visit and closes 15 minutes after the scheduled end. WebRTC media flows between browsers or through a configured TURN relay. Only session descriptions and timestamps go into PostgreSQL. The app clears descriptions at call end, cancellation or completion. Run the Phase 1 alert worker to clear abandoned expired sessions. Connected browsers poll every eight seconds. An application-level hang-up depends on the cooperating browsers. Peer network addresses may be visible.

Notes use append-only application writes with a composite visit and revision key. Role, doctor verification and ownership are checked on the server. Approved prescriptions preserve the doctor, authority, registration, patient name, visit date and doctor-entered details. The issuance notification and audit entry commit in the same transaction. A prescription prevents visit cancellation or deletion. Review retention and deletion policies before deployment.

The reference confirms an issuance record only. It does not authenticate a printed document's contents. The PDF is rendered in the browser from a canvas, so the text is rasterized. The demo has no legally qualified signing workflow, amendment or prescription withdrawal process. Use fictional data only.

## Setup and validation

After Phase 1, review and apply [phase2.sql](../frontend/prisma/postgres/phase2.sql) once to a disposable PostgreSQL database. In frontend/ run Prisma generation and the production build. For cross-network testing configure STUN_URL and a trusted TURN_URL with the server-only TURN_SECRET in the [environment template](../frontend/.env.example). TURN uses temporary credentials expiring with the visit. No external relay was provisioned. Test separate networks and devices before release.

Run the [Phase 1 integration commands](phase-1.md#repeatable-test-setup). The suite includes [consultation checks](../frontend/tests/consult.mjs). The optional Chrome suite needs playwright-core and jsqr accessible through NODE_PATH. It uses simulated devices, two browser contexts, a downloaded PDF and an anonymous verification page. It exercises screen sharing, mute, hang-up, source isolation, revision conflicts and duplicate approval prevention.

### Local response times

Production Next.js on localhost with disposable PostgreSQL, one synthetic visit and an authenticated patient. These are wall-clock measurements including JSON decoding. Sequential samples exclude one warm-up. Concurrent samples used eight workers making ten requests each. Results are specific to this local run.

| Read | Requests | Median | p95 |
|---|---:|---:|---:|
| Consultation | 40 | 1.7 ms | 2.7 ms |
| Video status, no active call | 40 | 1.8 ms | 2.2 ms |
| Notifications | 40 | 1.4 ms | 1.9 ms |
| Consultation, eight concurrent workers | 80 | 6.3 ms | 13.5 ms |

The care endpoints select only the session identity and role fields needed for access, omit patient profiles from frequent reads, and batch competing booking notifications. Call status uses the visit index. PDF and QR code dependencies load on demand. Remote database latency, large histories, cold starts, real device compatibility and TURN capacity remain unmeasured.
