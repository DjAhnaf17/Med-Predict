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
    const registration = await context.request.post(
      base + "/api/auth/register",
      {
        data: {
          email,
          password,
          confirmPassword: password,
          fullName: "Test Account",
          acceptedConsent: true,
        },
      },
    );
    assert.equal(registration.status(), 201);
    assert.equal(
      (await context.request.get(base + "/api/auth/me")).status(),
      401,
    );
    const activation = mailbox.shift();
    assert.ok(activation?.startsWith("/activate?"));
    await page.goto(base + activation);
    await page.getByRole("button", { name: "Activate my account" }).click();
    await page.getByText(/Your account is active/).waitFor();
    if (doctor)
      await db.user.update({ where: { email }, data: { role: "DOCTOR" } });
    async function login(tab) {
      await tab.locator("#login-email").fill(email);
      await tab.locator("#login-password").fill(password);
      const [res] = await Promise.all([
        tab.waitForResponse((r) => r.url() === base + "/api/auth/login"),
        tab.locator('button[type="submit"]').click(),
      ]);
      const data = await res.json();
      assert.equal(data.otpRequired, true);
      const code = mailbox.shift();
      assert.ok(code);
      for (let i = 0; i < 6; i++)
        await tab.getByLabel("Digit " + (i + 1), { exact: true }).fill(code[i]);
      await tab.locator('button[type="submit"]').click();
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
    await page.goto(base + (doctor ? "/doctor/login" : "/"));
    if (!doctor)
      await page.getByRole("link", { name: "Patient sign in" }).click();
    await login(page);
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
      await extra.locator("#login-password").waitFor();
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
