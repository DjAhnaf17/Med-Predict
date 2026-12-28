// Integration suite for a disposable local PostgreSQL server and Next.js instance.
import { PrismaClient } from "@prisma/client";
import { createHash, randomInt, randomUUID } from "node:crypto";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";

const base = "http://127.0.0.1:35981";
assert.equal(new URL(process.env.DATABASE_URL).host, "127.0.0.1:55781");
assert.equal(process.env.MED_TEST_DB, "disposable");
const db = new PrismaClient();
const run = randomUUID();
async function request(cookie, path, body, status = 200) {
  const response = await fetch(base + "/api/" + path, {
    headers: { cookie, "content-type": "application/json" },
    ...(body
      ? {
          method: body.action && path === "appointments" ? "PATCH" : "POST",
          body: JSON.stringify(body),
        }
      : {}),
  });
  const json = await response.json();
  assert.equal(
    response.status,
    status,
    path + " " + response.status + " " + (json.error ?? ""),
  );
  return json;
}
async function actor(role) {
  const email = randomUUID() + "@example.invalid";
  const { id } = await db.user.create({
    data: {
      email,
      emailVerifiedAt: new Date(),
      role,
      fullName: role + " Test",
      specialty: role === "DOCTOR" ? "General Medicine" : null,
      passwordHash: "disabled",
    },
  });
  const code = String(randomInt(100000, 1000000));
  const challenge = await db.emailOtp.create({
    data: {
      email,
      userId: id,
      expiresAt: new Date(Date.now() + 60000),
      codeHash: createHash("sha256")
        .update(email + ":" + code)
        .digest("hex"),
    },
  });
  const verify = () =>
    fetch(base + "/api/auth/otp/verify", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ challengeId: challenge.id, code }),
    });
  const attempts = await Promise.all([verify(), verify()]);
  assert.equal(attempts.filter((r) => r.ok).length, 1);
  const cookie = attempts
    .find((r) => r.ok)
    .headers.get("set-cookie")
    .split(";")[0];
  return { id, cookie, api: (...args) => request(cookie, ...args) };
}
async function test() {
  const admin = await actor("ADMIN"),
    doc = await actor("DOCTOR"),
    patient = await actor("PATIENT"),
    outside = await actor("PATIENT");
  const startsAt = new Date(
    Math.ceil((Date.now() + 7200000) / 900000) * 900000,
  ).toISOString();
  const slot = { times: [startsAt], duration: 45 };
  await doc.api("slots", slot, 403);
  await doc.api("credentials", {
    authority: "Test Register",
    registration: run,
    evidence: "Synthetic document",
  });
  const review = async (status) => {
    const current = (await admin.api("credentials")).find(
      (v) => v.userId === doc.id,
    );
    const decision = { userId: doc.id, version: current.updatedAt, status };
    await patient.api("credentials", decision, 403);
    await admin.api("credentials", decision);
    await admin.api("credentials", decision, 409);
  };
  await review("VERIFIED");
  await doc.api("slots", slot);
  await doc.api(
    "slots",
    {
      times: [new Date(Date.parse(startsAt) + 900000).toISOString()],
      duration: 30,
    },
    409,
  );
  const [available] = await patient.api("slots?doctorId=" + doc.id);
  assert.equal(available.duration, 45);
  const booking = { doctorId: doc.id, startsAt };
  const directory = await patient.api("appointments?directory=1");
  assert.deepEqual(Object.keys(directory), ["doctors"]);
  assert.ok(directory.doctors.some(d => d.id === doc.id));
  await patient.api("appointments", {...booking,slotId:"replaced"},409);
  const report = await db.symptomCheck.create({
    data: {
      userId: patient.id,
      symptoms: '["test"]',
      predictions: "[]",
      topCondition: "Synthetic",
    },
  });
  await outside.api(
    "appointments",
    { ...booking, reportId: report.id, consent: true },
    404,
  );
  await patient.api("appointments", { ...booking, reportId: report.id }, 400);
  const { id } = await patient.api(
    "appointments",
    { ...booking, reportId: report.id, consent: true },
    201,
  );
  await outside.api("appointments", booking, 201);
  await doc.api("slots", { remove: available.id }, 409);
  const path = "messages?visit=" + id;
  const read = { action: "read" };
  await patient.api(path, read, 404);
  await doc.api("appointments", { id, action: "accept" });
  assert.equal(
    (await outside.api("appointments")).appointments[0].status,
    "DECLINED",
  );
  await patient.api("notices", { emailAlerts: true });
  for (let i = 0; i < 2; i++)
    execFileSync(process.execPath, ["scripts/process-alerts.mjs"], {
      env: { ...process.env, SMTP_USER: "", SMTP_PASS: "" },
    });
  const reminders = await db.notice.findMany({
    where: { visitId: id, kind: "Appointment within 24 hours" },
  });
  assert.equal(reminders.length, 2);
  assert.equal(reminders.filter((n) => n.retryAt).length, 1);
  await patient.api("notices", { emailAlerts: false });
  assert.equal(
    await db.notice.count({ where: { visitId: id, retryAt: { not: null } } }),
    0,
  );
  await outside.api(path, read, 404);
  await admin.api(path, read, 403);
  const send = {
    action: "send",
    clientId: randomUUID(),
    text: "Synthetic question",
  };
  await patient.api(path, send, 201);
  await patient.api(path, send);
  await patient.api(path, { action: "typing" });
  const inbox = await doc.api("notices");
  assert.equal(inbox.threads[id], 1);
  const room = await doc.api(path, read);
  assert.equal(room.messages.length, 1);
  assert.equal(room.typing, true);
  assert.equal((await patient.api(path, read)).messages[0].read, true);
  assert.equal((await doc.api("notices")).threads[id], undefined);
  if(process.env.CARE_RESPONSIVE) await (await import("./responsive.mjs")).default({base,patient,doc,admin});
  await (await import("./consult.mjs")).default({base,doc,patient,admin,outside,db,id});
  if (process.env.CARE_BROWSER)
    await (
      await import("./care-browser.mjs")
    ).default({ base, doc, patient, admin });
  await doc.api("appointments", {
    id,
    action: "recommend",
    recommendation: "Synthetic note",
  });
  await patient.api(path, { ...send, clientId: randomUUID() }, 409);
  assert.equal((await patient.api(path, read)).open, false);
  await review("REVOKED");
  await doc.api("consult?visit="+id,undefined,404);
  await doc.api(path, read, 404);
  assert.equal((await doc.api("appointments")).appointments.length, 0);
  console.log(
    "PASS — OTP replay, approval, overlap, report consent, isolation, messages, receipts, closure, revocation",
  );
}
try {
  await test();
} finally {
  await db.$disconnect();
}
