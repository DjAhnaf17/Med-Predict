import { createHash, createHmac, timingSafeEqual } from "node:crypto";

export interface RxIntegrity {
  algorithm: "HMAC-SHA256";
  serial: string;
  contentHash: string;
  signature: string;
  issuedAt: string;
  expiresAt: string;
  keyMode: "dedicated" | "derived";
}

export interface RxPayload {
  doctor: string;
  specialty: string | null;
  authority: string;
  registration: string;
  patient: string;
  date: string;
  diagnosis: string;
  medications: {
    name: string;
    dose: string;
    frequency: string;
    duration: string;
  }[];
  instructions: string;
  followUp: string;
}

export interface SignedRxDocument extends RxPayload {
  _integrity?: RxIntegrity;
}

function getSigningKey(): { key: Buffer; mode: "dedicated" | "derived" } {
  const dedicated = process.env.RX_SIGNING_SECRET?.trim();
  if (dedicated && dedicated.length >= 16) {
    return {
      key: createHash("sha256").update(`med-predict-rx:${dedicated}`).digest(),
      mode: "dedicated",
    };
  }
  // Stable across serverless restarts when RX_SIGNING_SECRET is not yet set.
  const fallback =
    process.env.SESSION_SECRET ||
    process.env.DATABASE_URL ||
    process.env.SMTP_PASS ||
    "med-predict-local-dev-rx-key";
  return {
    key: createHash("sha256")
      .update(`med-predict-rx-derived-v1:${fallback}`)
      .digest(),
    mode: "derived",
  };
}

function canonicalize(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalize(item)).join(",")}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([k]) => k !== "_integrity")
    .sort(([a], [b]) => a.localeCompare(b));
  return `{${entries
    .map(([k, v]) => `${JSON.stringify(k)}:${canonicalize(v)}`)
    .join(",")}}`;
}

export function computeRxContentHash(payload: RxPayload): string {
  return createHash("sha256").update(canonicalize(payload)).digest("hex");
}

export function signRxDocument(
  payload: RxPayload,
  code: string,
  issuedAtDate = new Date(),
  validityDays = 90,
): SignedRxDocument {
  const issuedAt = issuedAtDate.toISOString();
  const expiresAt = new Date(
    issuedAtDate.getTime() + validityDays * 86_400_000,
  ).toISOString();
  const serial = `MPX-${issuedAtDate.getUTCFullYear()}-${code.slice(-8).toUpperCase()}`;
  const contentHash = computeRxContentHash(payload);
  const { key, mode } = getSigningKey();
  const signature = createHmac("sha256", key)
    .update(`${serial}|${code}|${issuedAt}|${expiresAt}|${contentHash}`)
    .digest("hex");

  return {
    ...payload,
    _integrity: {
      algorithm: "HMAC-SHA256",
      serial,
      contentHash,
      signature,
      issuedAt,
      expiresAt,
      keyMode: mode,
    },
  };
}

export type VerifyRxResult = {
  authentic: boolean;
  legacy: boolean;
  expired: boolean;
  reason: string;
  serial: string;
  contentHash: string;
  issuedAt: string;
  expiresAt: string | null;
  signatureMatch: boolean | null;
  keyMode: "dedicated" | "derived" | null;
};

export function verifyRxDocument(
  rawDocument: unknown,
  code: string,
  approvedAt: Date,
): VerifyRxResult {
  const doc = (rawDocument ?? {}) as Partial<SignedRxDocument>;
  const { _integrity, ...rest } = doc;
  const payload = rest as RxPayload;
  const computedHash = computeRxContentHash(payload);

  if (!_integrity || !_integrity.signature || !_integrity.contentHash) {
    return {
      authentic: true,
      legacy: true,
      expired: false,
      reason: "Pre-signing legacy record matched database reference.",
      serial: `MPX-${approvedAt.getUTCFullYear()}-${code.slice(-8).toUpperCase()}`,
      contentHash: computedHash,
      issuedAt: approvedAt.toISOString(),
      expiresAt: null,
      signatureMatch: null,
      keyMode: null,
    };
  }

  const hashMatches = safeHexEqual(computedHash, _integrity.contentHash);
  const { key } = getSigningKey();
  const expectedSig = createHmac("sha256", key)
    .update(
      `${_integrity.serial}|${code}|${_integrity.issuedAt}|${_integrity.expiresAt}|${_integrity.contentHash}`,
    )
    .digest("hex");
  const sigMatches = safeHexEqual(expectedSig, _integrity.signature);
  const expired =
    Number.isFinite(Date.parse(_integrity.expiresAt)) &&
    Date.parse(_integrity.expiresAt) < Date.now();

  if (!hashMatches) {
    return {
      authentic: false,
      legacy: false,
      expired,
      reason: "Document content hash does not match the signed record.",
      serial: _integrity.serial,
      contentHash: computedHash,
      issuedAt: _integrity.issuedAt,
      expiresAt: _integrity.expiresAt,
      signatureMatch: false,
      keyMode: _integrity.keyMode,
    };
  }

  if (!sigMatches) {
    return {
      authentic: false,
      legacy: false,
      expired,
      reason: "Server HMAC signature verification failed.",
      serial: _integrity.serial,
      contentHash: computedHash,
      issuedAt: _integrity.issuedAt,
      expiresAt: _integrity.expiresAt,
      signatureMatch: false,
      keyMode: _integrity.keyMode,
    };
  }

  return {
    authentic: !expired,
    legacy: false,
    expired,
    reason: expired
      ? "Signature is valid, but this prescription has expired."
      : "Content hash and HMAC-SHA256 server signature verified.",
    serial: _integrity.serial,
    contentHash: computedHash,
    issuedAt: _integrity.issuedAt,
    expiresAt: _integrity.expiresAt,
    signatureMatch: true,
    keyMode: _integrity.keyMode,
  };
}

function safeHexEqual(a: string, b: string): boolean {
  if (!/^[0-9a-f]+$/i.test(a) || !/^[0-9a-f]+$/i.test(b) || a.length !== b.length) {
    return false;
  }
  return timingSafeEqual(Buffer.from(a, "hex"), Buffer.from(b, "hex"));
}

export function maskPersonName(fullName: string): string {
  const parts = fullName.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "Patient";
  return parts
    .map((p) => (p.length <= 2 ? `${p[0]}*` : `${p[0]}${"*".repeat(Math.min(p.length - 1, 4))}`))
    .join(" ");
}
