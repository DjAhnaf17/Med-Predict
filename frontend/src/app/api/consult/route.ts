import { randomBytes } from "node:crypto";
import type { Prisma } from "@prisma/client";
import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { atomic, guard, notify, reply, fail } from "@/lib/care";
import { visitAccess } from "@/lib/consult";
import { prisma } from "@/lib/prisma";
import { signRxDocument } from "@/lib/rx-signing";
const required = z.string().trim().min(1).max(100);
const medication = z
  .object({
    name: required,
    dose: required,
    frequency: required,
    duration: required,
  })
  .strict();
const form = z.discriminatedUnion("action", [
  z.object({
    action: z.literal("note"),
    version: z.int().nonnegative(),
    text: z.string().trim().min(1).max(8000),
  }),
  z.object({
    action: z.literal("approve"),
    approved: z.literal(true),
    diagnosis: z.string().trim().min(1).max(500),
    medications: z.array(medication).min(1).max(8),
    instructions: z.string().trim().max(1000),
    followUp: z.union([z.iso.date(), z.literal("")]),
  }),
]);
const revision = { text: true, version: true, createdAt: true };
export async function GET(req: Request) {
  const u = await getCareActor(),
    params = new URL(req.url).searchParams;
  if (!u || !["DOCTOR", "PATIENT"].includes(u.role))
    return fail("Sign in.", 403);
  const doctor = u.role === "DOCTOR",
    visitId = params.get("visit") ?? "";
  const version = Number(params.get("version") || 0);
  if (!Number.isSafeInteger(version) || version < 0 || version > 2147483647)
    return fail("Invalid revision.");
  const visit = await prisma.appointment.findFirst({
    where: {
      ...(doctor ? visitAccess(visitId, u) : { id: visitId, patientId: u.id }),
      status: { in: ["ACCEPTED", "COMPLETED"] },
    },
    select: {
      prescription: {
        select: { document: true, code: true, approvedAt: true },
      },
      ...(doctor
        ? {
            revisions: {
              where: { authorId: u.id, ...(version ? { version } : {}) },
              take: 1,
              orderBy: { version: "desc" as const },
              select: revision,
            },
          }
        : {}),
    },
  });
  if (!visit) return fail("Visit unavailable.", 404);
  return reply({
    prescription: visit.prescription,
    ...(doctor ? { note: visit.revisions[0] ?? null } : {}),
  });
}
export async function POST(req: Request) {
  const u = await getCareActor();
  if (u?.role !== "DOCTOR") return fail("Doctor required.", 403);
  const err = guard(req, u.id);
  if (err) return err;
  const visitId = new URL(req.url).searchParams.get("visit") ?? "";
  const parsed = form.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return fail("Check all required fields and approval.");
  const input = parsed.data;
  return atomic(async (tx) => {
    const v = await tx.appointment.findFirst({
      where: {
        ...visitAccess(visitId, u),
        status: { in: ["ACCEPTED", "COMPLETED"] },
      },
      select: {
        startsAt: true,
        patientId: true,
        doctor: {
          select: {
            fullName: true,
            specialty: true,
            credential: { select: { registration: true, authority: true } },
          },
        },
        patient: { select: { fullName: true } },
      },
    });
    if (!v || !v.doctor.credential) return fail("Visit unavailable.", 404);
    let action: string;
    if (input.action === "note") {
      const last = await tx.clinicalRevision.findFirst({
        where: { visitId },
        orderBy: { version: "desc" },
        select: { version: true },
      });
      if ((last?.version ?? 0) !== input.version)
        return fail(
          "A newer note exists. Copy your edits before reloading.",
          409,
        );
      await tx.clinicalRevision.create({
        data: {
          visitId,
          authorId: u.id,
          text: input.text,
          version: input.version + 1,
        },
      });
      action = "PRIVATE_NOTE_V" + (input.version + 1);
    } else {
      if (+v.startsAt > Date.now())
        return fail("Approval opens at the appointment time.", 409);
      if (
        input.followUp &&
        input.followUp < new Date().toISOString().slice(0, 10)
      )
        return fail("Check the follow-up date.");
      const { diagnosis, medications, instructions, followUp } = input;
      const document = {
        doctor: v.doctor.fullName,
        specialty: v.doctor.specialty,
        ...v.doctor.credential,
        patient: v.patient.fullName,
        date: v.startsAt.toISOString(),
        diagnosis,
        medications,
        instructions,
        followUp,
      };
      const code = randomBytes(32).toString("hex");
      const approvedAt = new Date();
      const signedDocument = signRxDocument(document, code, approvedAt);
      await tx.prescription.create({
        data: {
          visitId,
          document: signedDocument as unknown as Prisma.InputJsonValue,
          code,
          approvedAt,
          approvedBy: u.id,
        },
      });
      await notify(tx, v.patientId, "Prescription available", visitId, visitId);
      action = "PRESCRIPTION_APPROVED";
    }
    await tx.adminAuditLog.create({
      data: {
        actorId: u.id,
        actorEmail: u.email,
        action,
        targetType: "APPOINTMENT",
        targetId: visitId,
        summary:
          input.action === "note"
            ? "Private note revision saved"
            : "Prescription approved",
      },
    });
    return reply({ ok: true }, 201);
  });
}
