import { randomBytes } from "node:crypto";
import { z } from "zod";
import { getCareActor, hashPassword } from "@/lib/auth";
import { atomic, fail, guard, reply } from "@/lib/care";
import {
  ACTIVATION_OTP_TTL_MINUTES,
  generateOtpCode,
  hashOtpCode,
  sendLoginOtpEmail,
} from "@/lib/otp";
import { prisma } from "@/lib/prisma";

const onboardDoctorSchema = z.object({
  fullName: z.string().trim().min(2).max(120),
  email: z.string().trim().email().max(180),
  specialty: z.string().trim().min(2).max(100),
  authority: z.string().trim().min(2).max(120),
  registration: z.string().trim().min(2).max(120),
  evidence: z.string().trim().max(200).optional(),
  autoVerify: z.boolean().optional(),
});

export async function GET() {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);

  const now = new Date();
  const doctors = await prisma.user.findMany({
    where: { role: "DOCTOR" },
    orderBy: { createdAt: "desc" },
    select: {
      id: true,
      email: true,
      fullName: true,
      specialty: true,
      emailVerifiedAt: true,
      createdAt: true,
      credential: {
        select: {
          registration: true,
          authority: true,
          evidence: true,
          status: true,
          reviewedBy: true,
          updatedAt: true,
        },
      },
      slots: {
        where: { startsAt: { gte: now } },
        select: { id: true },
      },
      consultations: {
        select: {
          status: true,
          prescription: { select: { code: true } },
        },
      },
    },
  });

  const allRxRefs = doctors.flatMap((d) =>
    d.consultations
      .map((c) => c.prescription?.code.slice(-12))
      .filter((ref): ref is string => Boolean(ref)),
  );
  const revokedLogs =
    allRxRefs.length > 0
      ? await prisma.adminAuditLog.findMany({
          where: {
            action: "PRESCRIPTION_REVOKED",
            targetType: "PRESCRIPTION",
            targetId: { in: allRxRefs },
          },
          select: { targetId: true },
        })
      : [];
  const revokedSet = new Set(revokedLogs.map((l) => l.targetId));

  const payload = doctors.map((d) => {
    const pendingVisits = d.consultations.filter((c) => c.status === "PENDING").length;
    const acceptedVisits = d.consultations.filter((c) => c.status === "ACCEPTED").length;
    const completedVisits = d.consultations.filter((c) => c.status === "COMPLETED").length;
    const rxRefs = d.consultations
      .map((c) => c.prescription?.code.slice(-12))
      .filter((ref): ref is string => Boolean(ref));
    const revokedRx = rxRefs.filter((ref) => revokedSet.has(ref)).length;

    return {
      id: d.id,
      email: d.email,
      fullName: d.fullName,
      specialty: d.specialty || "General Medicine",
      emailVerifiedAt: d.emailVerifiedAt?.toISOString() ?? null,
      createdAt: d.createdAt.toISOString(),
      upcomingSlots: d.slots.length,
      stats: {
        pendingVisits,
        acceptedVisits,
        completedVisits,
        issuedRx: rxRefs.length,
        revokedRx,
      },
      credential: d.credential
        ? {
            registration: d.credential.registration,
            authority: d.credential.authority,
            evidence: d.credential.evidence,
            status: d.credential.status,
            reviewedBy: d.credential.reviewedBy,
            updatedAt: d.credential.updatedAt.toISOString(),
          }
        : null,
    };
  });

  return reply({ doctors: payload });
}

export async function POST(req: Request) {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);
  const err = guard(req, actor.id);
  if (err) return err;

  const parsed = onboardDoctorSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Check all required doctor details and try again.");
  }

  const input = parsed.data;
  const normalizedEmail = input.email.toLowerCase();
  const tempPassword = randomBytes(18).toString("base64url");
  const passwordHash = await hashPassword(tempPassword);
  const otpCode = generateOtpCode();

  return atomic(async (tx) => {
    const existing = await tx.user.findUnique({
      where: { email: normalizedEmail },
      select: { id: true },
    });
    if (existing) {
      return fail("An account with this email already exists.", 409);
    }

    const doc = await tx.user.create({
      data: {
        fullName: input.fullName,
        email: normalizedEmail,
        passwordHash,
        role: "DOCTOR",
        specialty: input.specialty,
        credential: {
          create: {
            authority: input.authority.toUpperCase(),
            registration: input.registration.toUpperCase(),
            evidence: input.evidence?.trim() || "Admin-onboarded demo record",
            status: input.autoVerify ? "VERIFIED" : "PENDING",
            reviewedBy: input.autoVerify ? actor.id : null,
          },
        },
      },
      select: { id: true, email: true, fullName: true, specialty: true },
    });

    await tx.emailOtp.create({
      data: {
        userId: doc.id,
        email: normalizedEmail,
        codeHash: hashOtpCode(normalizedEmail, otpCode),
        purpose: "VERIFY_EMAIL",
        expiresAt: new Date(Date.now() + ACTIVATION_OTP_TTL_MINUTES * 60_000),
      },
    });

    await tx.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: "DOCTOR_ONBOARDED",
        targetType: "DOCTOR",
        targetId: doc.id,
        summary: `Onboarded ${doc.fullName} (${doc.specialty}) as ${input.autoVerify ? "VERIFIED" : "PENDING"}`,
      },
    });

    // Best-effort activation email; do not leak temp password in API response or logs.
    let emailSent = false;
    try {
      const sent = await sendLoginOtpEmail({
        to: normalizedEmail,
        fullName: input.fullName,
        code: otpCode,
        purpose: "VERIFY_EMAIL",
      });
      emailSent = sent.deliveredVia === "smtp";
    } catch {
      emailSent = false;
    }

    return reply(
      {
        ok: true,
        doctorId: doc.id,
        emailSent,
        message: emailSent
          ? `Doctor account created and activation OTP sent to ${normalizedEmail}.`
          : "Doctor account created. SMTP unavailable — resend activation OTP from the patient/doctor drawer.",
      },
      201,
    );
  });
}
