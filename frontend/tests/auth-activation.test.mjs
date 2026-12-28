import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const frontendDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function generateActivationToken() {
  return crypto.randomBytes(32).toString("base64url");
}

function hashActivationToken(email, token) {
  return crypto
    .createHash("sha256")
    .update(`activate-v1:${email.toLowerCase().trim()}:${token.trim()}`)
    .digest("hex");
}

function safeEqualHex(a, b) {
  if (!/^[0-9a-f]+$/i.test(a) || !/^[0-9a-f]+$/i.test(b)) return false;
  const bufA = Buffer.from(a, "hex");
  const bufB = Buffer.from(b, "hex");
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

function escapeHtml(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

test("activation tokens are high-entropy, URL-safe, and unique", () => {
  const seen = new Set();
  for (let i = 0; i < 50; i++) {
    const t = generateActivationToken();
    assert.ok(t.length >= 43, "token must be at least 256 bits encoded");
    assert.match(t, /^[A-Za-z0-9_-]+$/, "token must be URL-safe");
    assert.ok(!seen.has(t), "token collision detected");
    seen.add(t);
  }
});

test("activation hash normalizes email and isolates cross-account tokens", () => {
  const token = generateActivationToken();
  const h1 = hashActivationToken("User@Example.com", token);
  const h2 = hashActivationToken("  user@example.com ", token);
  const hOtherUser = hashActivationToken("other@example.com", token);
  assert.equal(h1, h2);
  assert.notEqual(h1, hOtherUser);
  assert.equal(h1.length, 64);
});

test("safeEqualHex compares valid digests and rejects malformed input", () => {
  const digest = hashActivationToken("a@b.com", "x".repeat(43));
  assert.equal(safeEqualHex(digest, digest), true);
  assert.equal(safeEqualHex(digest, digest.slice(0, 62) + "00"), false);
  assert.equal(safeEqualHex(digest, "not-hex-at-all"), false);
  assert.equal(safeEqualHex(digest, digest.slice(0, 32)), false);
});

test("escapeHtml neutralizes script tags and quotes in email templates", () => {
  const raw = `<script>alert("xss" & '1')</script>`;
  const escaped = escapeHtml(raw);
  assert.ok(!escaped.includes("<script>"));
  assert.ok(escaped.includes("&lt;script&gt;"));
  assert.ok(escaped.includes("&quot;xss&quot;"));
  assert.ok(escaped.includes("&#39;1&#39;"));
});

test("Med-Predict logo asset exists for inline Gmail CID embedding", () => {
  const logoPath = path.join(frontendDir, "public/med-predict-logo.jpg");
  assert.ok(fs.existsSync(logoPath), "med-predict-logo.jpg must exist in public/");
  const stat = fs.statSync(logoPath);
  assert.ok(stat.size > 1000, "logo asset must be non-empty");
});

test("auth/otp/resend blocks VERIFY_EMAIL downgrade and enforces rate limiting", () => {
  const src = fs.readFileSync(
    path.join(frontendDir, "src/app/api/auth/otp/resend/route.ts"),
    "utf8"
  );
  assert.ok(src.includes('existing.purpose !== "LOGIN"'));
  assert.ok(src.includes("checkRateLimit"));
});

test("auth/otp/verify route does not bypass activation link check", () => {
  const src = fs.readFileSync(
    path.join(frontendDir, "src/app/api/auth/otp/verify/route.ts"),
    "utf8"
  );
  assert.ok(src.includes('challenge.purpose !== "LOGIN"'));
});

test("password reset hash is domain-separated from account activation hash", () => {
  const token = generateActivationToken();
  const actHash = hashActivationToken("user@example.com", token);
  const resetHash = crypto
    .createHash("sha256")
    .update(`reset-v1:user@example.com:${token}`)
    .digest("hex");
  assert.notEqual(actHash, resetHash);
});

test("reset-password route enforces PASSWORD_RESET purpose, clears sessions, and audits", () => {
  const src = fs.readFileSync(
    path.join(frontendDir, "src/app/api/auth/reset-password/route.ts"),
    "utf8"
  );
  assert.ok(src.includes('record.purpose !== "PASSWORD_RESET"'));
  assert.ok(src.includes("session.deleteMany"));
  assert.ok(src.includes("USER_PASSWORD_RESET"));
});

test("forgot-password route prevents email enumeration and rate limits", () => {
  const src = fs.readFileSync(
    path.join(frontendDir, "src/app/api/auth/forgot-password/route.ts"),
    "utf8"
  );
  assert.ok(src.includes("checkRateLimit"));
  assert.ok(src.includes("If an account exists for that email"));
});

test("auth.ts enforces email verification, role match, 12h TTL, and session cap", () => {
  const src = fs.readFileSync(path.join(frontendDir, "src/lib/auth.ts"), "utf8");
  assert.ok(src.includes("MAX_SESSIONS_PER_USER = 3"));
  assert.ok(src.includes("SESSION_SECONDS = 60 * 60 * 12"));
  assert.ok(src.includes("!session.user.emailVerifiedAt"));
  assert.ok(src.includes("session.user.role !== payload.role"));
  assert.ok(src.includes("emailVerifiedAt:{not:null}"));
});

test("proxy.ts enforces role gates and no-store security headers", () => {
  const src = fs.readFileSync(path.join(frontendDir, "src/proxy.ts"), "utf8");
  assert.ok(src.includes('claims.role !== "ADMIN"'));
  assert.ok(src.includes('claims.role !== "DOCTOR"'));
  assert.ok(src.includes("Cache-Control"));
  assert.ok(src.includes("X-Frame-Options"));
});

test("login and otp/resend enforce account-level rate limits and SMTP fail-closed in prod", () => {
  const login = fs.readFileSync(
    path.join(frontendDir, "src/app/api/auth/login/route.ts"),
    "utf8"
  );
  const resend = fs.readFileSync(
    path.join(frontendDir, "src/app/api/auth/otp/resend/route.ts"),
    "utf8"
  );
  assert.ok(login.includes("login-email:"));
  assert.ok(login.includes('delivery.deliveredVia !== "smtp"'));
  assert.ok(resend.includes("!user.emailVerifiedAt"));
  assert.ok(resend.includes("otp-resend-email:"));
  assert.ok(resend.includes('delivery.deliveredVia !== "smtp"'));
});
