import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import { prisma } from "@/lib/prisma";
import { sendPrescriptionPdfEmail } from "@/lib/rx-email";
import { generateSignedRxPdfBuffer } from "@/lib/rx-email-pdf";
import type { SignedRxDocument } from "@/lib/rx-signing";

const emailSchema = z.object({
  visitId: z.string().trim().min(1).max(100),
  toEmail: z.union([z.string().trim().email().max(180), z.literal("")]).optional(),
});

export async function POST(req: Request) {
  const actor = await getCareActor();
  if (!actor || !["DOCTOR", "PATIENT", "ADMIN"].includes(actor.role)) {
    return fail("Sign in required.", 403);
  }
  const err = guard(req, actor.id);
  if (err) return err;

  const parsed = emailSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Enter a valid recipient email address (or leave blank to use the patient account email).");
  }

  const { visitId, toEmail } = parsed.data;
  const rx = await prisma.prescription.findUnique({
    where: { visitId },
    select: {
      code: true,
      approvedAt: true,
      document: true,
      visit: {
        select: {
          patientId: true,
          doctorId: true,
          patient: { select: { fullName: true, email: true } },
          doctor: { select: { fullName: true } },
        },
      },
    },
  });

  if (!rx) return fail("Prescription not found.", 404);
  if (actor.role === "PATIENT" && rx.visit.patientId !== actor.id) {
    return fail("Access denied.", 403);
  }
  if (actor.role === "DOCTOR" && rx.visit.doctorId !== actor.id) {
    return fail("Access denied.", 403);
  }

  const recipientEmail = (toEmail && toEmail.trim()) || rx.visit.patient.email;
  const origin =
    req.headers.get("origin") ||
    process.env.NEXT_PUBLIC_APP_URL?.trim() ||
    "https://med-predict.vercel.app";
  const verifyUrl = `${origin.replace(/\/$/, "")}/verify-prescription#${rx.code}`;
  const doc = (rx.document ?? {}) as Partial<SignedRxDocument>;

  try {
    const { buffer, serial, filename } = await generateSignedRxPdfBuffer({
      code: rx.code,
      approvedAt: rx.approvedAt,
      document: doc,
      verifyUrl,
    });

    await sendPrescriptionPdfEmail({
      to: recipientEmail,
      recipientName: rx.visit.patient.fullName,
      doctorName: doc.doctor || rx.visit.doctor.fullName,
      serial,
      reference: rx.code.slice(-12),
      contentHash: doc._integrity?.contentHash,
      issuedAt: rx.approvedAt,
      verifyUrl,
      pdfBuffer: buffer,
      filename,
    });

    await prisma.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: "RX_EMAIL_PDF_SENT",
        targetType: "PRESCRIPTION",
        targetId: rx.code.slice(-12),
        summary: `Emailed signed PDF (${serial}) via Gmail SMTP`,
      },
    });

    return reply({
      sent: true,
      to: recipientEmail,
      serial,
      filename,
      message: `Signed PDF (${filename}) emailed to ${recipientEmail}.`,
    });
  } catch (e) {
    return fail(
      e instanceof Error ? e.message : "Could not send prescription email.",
      502,
    );
  }
}
