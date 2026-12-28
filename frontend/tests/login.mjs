// Run only with the disposable database and local test SMTP settings in README.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { randomUUID } from "node:crypto";
import { PrismaClient } from "@prisma/client";
const require = createRequire(import.meta.url);
const { SMTPServer } = require("smtp-server");
const { chromium } = require("playwright-core");
assert.equal(process.env.MED_TEST_DB, "disposable");
assert.equal(new URL(process.env.DATABASE_URL).host, "127.0.0.1:55781");
const base = "http://127.0.0.1:35981";
const db = new PrismaClient();
const mailbox = [];
const smtp = new SMTPServer({
  disabledCommands: ["STARTTLS"],
  allowInsecureAuth: true,
  onAuth(auth, _, cb) {
    cb(null, { user: auth.username });
  },
  onData(stream, _, cb) {
    let body = "";
    stream.on("data", (chunk) => (body += chunk));
    stream.on("end", () => {
      const decoded = body.replace(/=\r?\n/g, "").replace(/=3D/gi, "=");
      mailbox.push(
        decoded.match(/\/activate\?id=[\w-]+&token=[\w-]+/)?.[0] ??
          decoded.match(/sign-in code: (\d{6})/i)?.[1],
      );
      cb();
    });
  },
});
await new Promise((resolve) => smtp.listen(35982, "127.0.0.1", resolve));
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  for (const doctor of [false, true]) {
    const context = await browser.newContext();
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    const email = randomUUID() + "@example.invalid",
      password = randomUUID() + "A1!";
    const prefix = doctor ? "/doctor" : "";
    const post = (path, data) =>
      context.request.post(base + "/api/auth/" + path, { data });
    const payload = {
      email,
      password,
      confirmPassword: password,
      fullName: "Test Account",
      acceptedConsent: true,
    };
    if (doctor) {
      for (const invalid of [
        { role: "ADMIN" },
        { portal: "doctor" },
        {
          portal: "doctor",
          specialty: "General",
          credential: { status: "VERIFIED" },
        },
      ])
        assert.equal(
          (await post("register", { ...payload, ...invalid })).status(),
          400,
        );
    }
    await page.goto(base + "/login");
    await page.locator("#login-password").fill("temporary value");
    await page.getByRole("link", { name: "Doctor", exact: true }).click();
    await page.waitForURL(base + "/doctor/login");
    await page.getByRole("link", { name: "Patient", exact: true }).click();
    await page.waitForURL(base + "/login");
    assert.equal(await page.locator("#login-password").inputValue(), "");
    await page.getByRole("link", { name: "Create account" }).click();
    await page.waitForURL(base + "/register");
    const field = (id) => "#" + (doctor ? "doctor-" : "") + id;
    if (doctor)
      await page.getByRole("link", { name: "Doctor", exact: true }).click();
    await page.waitForURL(base + prefix + "/register");
    await page.locator("button[type=submit]:visible").click();
    await page.locator(field("register-name-error")).waitFor();
    await page.locator(field("register-name")).fill(payload.fullName);
    if (doctor)
      await page.locator(field("register-specialty")).fill("General medicine");
    await page.locator(field("register-email")).fill(email);
    await page.locator(field("register-password")).fill(password);
    await page.locator(field("register-confirm")).fill(password);
    await page.getByRole("checkbox").check();
    const [registration] = await Promise.all([
      page.waitForResponse((r) => r.url() === base + "/api/auth/register"),
      page.locator("button[type=submit]:visible").click(),
    ]);
    assert.equal(registration.status(), 201);
    assert.equal(
      (await context.request.get(base + "/api/auth/me")).status(),
      401,
    );
    await page.getByRole("heading", { name: "Check your email" }).waitFor();
    assert.equal(
      await page
        .getByRole("link", { name: "Go to sign in" })
        .getAttribute("href"),
      prefix + "/login",
    );
    const user = await db.user.findUniqueOrThrow({
      where: { email },
      select: {
        role: true,
        credential: true,
        patientProfile: true,
        emailVerifiedAt: true,
        specialty: true,
      },
    });
    assert.equal(user.role, doctor ? "DOCTOR" : "PATIENT");
    assert.equal(user.emailVerifiedAt, null);
    assert.equal(user.credential, null);
    assert.equal(user.specialty, doctor ? "General medicine" : null);
    assert.equal(!!user.patientProfile, !doctor);
    assert.equal(
      (await post("login", { email, password, doctor })).status(),
      403,
    );
    const activation = mailbox.shift();
    assert.ok(activation?.startsWith("/activate?"));
    await page.goto(base + activation);
    await page.getByRole("button", { name: "Activate my account" }).click();
    await page.getByText(/Your account is active/).waitFor();
    await page.getByRole("link", { name: "Continue to sign in" }).click();
    await page.waitForURL(base + prefix + "/login?activated=1");
    assert.equal(
      (await post("login", { email, password, doctor: !doctor })).status(),
      403,
    );
    async function login(tab) {
      await tab.locator(field("login-email")).fill(email);
      await tab.locator(field("login-password")).fill(password);
      const [res] = await Promise.all([
        tab.waitForResponse((r) => r.url() === base + "/api/auth/login"),
        tab.locator('button[type="submit"]:visible').click(),
      ]);
      const data = await res.json();
      assert.equal(data.otpRequired, true);
      const code = mailbox.shift();
      assert.ok(code);
      if (doctor) await tab.getByLabel("Digit 1", { exact: true }).fill(code);
      else
        for (let i = 0; i < 6; i++)
          await tab
            .getByLabel("Digit " + (i + 1), { exact: true })
            .fill(code[i]);
      await tab.locator('button[type="submit"]:visible').click();
      await tab.waitForURL(base + (doctor ? "/doctor" : "/dashboard"));
      assert.equal(
        (
          await context.request.post(base + "/api/auth/otp/resend", {
            data: { challengeId: data.challengeId },
          })
        ).status(),
        404,
      );
    }
    await login(page);
    if (doctor) {
      const schedule = await (
        await context.request.get(base + "/api/appointments")
      ).json();
      assert.equal(schedule.approved, false);
      assert.deepEqual(schedule.appointments, []);
      assert.equal(
        (
          await context.request.post(base + "/api/slots", {
            data: {
              times: [new Date(Date.now() + 86400000).toISOString()],
              duration: 30,
            },
          })
        ).status(),
        403,
      );
      assert.equal(
        (
          await context.request.post(base + "/api/credentials", {
            data: {
              registration: randomUUID(),
              authority: "Synthetic test",
              evidence: "Test reference",
            },
          })
        ).status(),
        200,
      );
      assert.equal(
        (await (await context.request.get(base + "/api/credentials")).json())
          .status,
        "PENDING",
      );
    }
    const session = (await context.cookies()).find(
      (c) => c.name === "med_predict_session",
    );
    assert.equal(session.expires, -1);
    const extra = await context.newPage();
    for (const link of [
      "/",
      "/login",
      "/doctor/login",
      "/login?next=/dashboard",
    ]) {
      await extra.goto(base + link);
      if (link === "/")
        await extra.getByRole("link", { name: "Patient sign in" }).click();
      await extra
        .locator("input[autocomplete=current-password]:visible")
        .waitFor();
      assert.equal(
        (await context.request.get(base + "/api/auth/me")).status(),
        200,
      );
      assert.equal(
        (await context.cookies()).find((c) => c.name === session.name).value,
        session.value,
      );
    }
    await page.reload();
    await page
      .getByLabel(/Notifications,/)
      .first()
      .waitFor();
    await extra.goto(base + (doctor ? "/doctor/login" : "/login"));
    await login(extra);
    assert.ok(
      (await context.cookies()).find((c) => c.name === session.name).value !==
        session.value,
    );
    await context.close();
    console.log(
      doctor ? "Doctor" : "Patient",
      "passed registration, OTP, active tabs, fresh login, cookie and resend tests",
    );
  }
} finally {
  await browser.close();
  smtp.close();
  await db.$disconnect();
}
