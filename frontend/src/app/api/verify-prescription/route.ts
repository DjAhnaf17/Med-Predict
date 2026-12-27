import { prisma } from "@/lib/prisma";
import { reply, fail } from "@/lib/care";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";
import {
  maskPersonName,
  verifyRxDocument,
  type SignedRxDocument,
} from "@/lib/rx-signing";

export async function POST(req: Request) {
  if (!checkRateLimit("rx:" + getClientIp(req.headers), 30, 60000).allowed) {
    return fail("Try again later.", 429);
  }
  const body = (await req.json().catch(() => null)) as {
    code?: unknown;
    expectedHash?: unknown;
  } | null;
  const code = body?.code;
  if (typeof code !== "string" || !/^[0-9a-f]{64}$/.test(code)) {
    return fail("Unrecognized reference.", 404);
  }

  const rx = await prisma.prescription.findUnique({
    where: { code },
    select: {
      approvedAt: true,
      document: true,
      visit: {
        select: {
          doctor: {
            select: {
              fullName: true,
              specialty: true,
              credential: {
                select: { status: true, authority: true, registration: true },
              },
            },
          },
        },
      },
    },
  });

  if (!rx) return fail("Unrecognized reference.", 404);

  const reference = code.slice(-12);
  const revocation = await prisma.adminAuditLog.findFirst({
    where: {
      action: "PRESCRIPTION_REVOKED",
      targetType: "PRESCRIPTION",
      targetId: reference,
    },
    orderBy: { createdAt: "desc" },
    select: { createdAt: true, summary: true },
  });

  const verification = verifyRxDocument(rx.document, code, rx.approvedAt);
  const doc = (rx.document ?? {}) as Partial<SignedRxDocument>;
  const hashProvided =
    typeof body?.expectedHash === "string" &&
    /^[0-9a-f]{64}$/i.test(body.expectedHash.trim());
  const expectedHashMatch = hashProvided
    ? body!.expectedHash!.toString().trim().toLowerCase() ===
      verification.contentHash.toLowerCase()
    : null;

  const status = revocation
    ? "REVOKED"
    : !verification.authentic
      ? verification.expired
        ? "EXPIRED"
        : "TAMPERED"
      : verification.legacy
        ? "LEGACY_VERIFIED"
        : "VERIFIED";

  return reply({
    status,
    reference,
    serial: verification.serial,
    approvedAt: rx.approvedAt,
    issuedAt: verification.issuedAt,
    expiresAt: verification.expiresAt,
    reason: revocation
      ? `Revoked on ${revocation.createdAt.toISOString().slice(0, 10)}: ${revocation.summary}`
      : verification.reason,
    algorithm: verification.legacy ? "DATABASE_REFERENCE" : "HMAC-SHA256",
    contentHash: verification.contentHash,
    expectedHashMatch,
    signatureMatch: verification.signatureMatch,
    doctor: {
      name: doc.doctor || rx.visit.doctor.fullName,
      specialty: doc.specialty ?? rx.visit.doctor.specialty ?? null,
      authority: doc.authority || rx.visit.doctor.credential?.authority || "N/A",
      registration:
        doc.registration || rx.visit.doctor.credential?.registration || "N/A",
      credentialStatus: rx.visit.doctor.credential?.status || "UNVERIFIED",
    },
    patientMasked: maskPersonName(doc.patient || "Patient"),
    medicationCount: Array.isArray(doc.medications) ? doc.medications.length : 0,
    revokedAt: revocation?.createdAt ?? null,
  });
}
