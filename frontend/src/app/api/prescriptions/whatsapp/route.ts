import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import { prisma } from "@/lib/prisma";
import { type SignedRxDocument } from "@/lib/rx-signing";
import {
  isMetaWhatsAppConfigured,
  sendPrescriptionWhatsApp,
} from "@/lib/whatsapp";

const requestSchema = z.object({
  visitId: z.string().trim().min(1).max(100),
  phone: z.string().trim().min(10).max(25),
});

export async function GET() {
  const actor = await getCareActor();
  if (!actor) return fail("Sign in required.", 401);
  return reply({ metaConfigured: isMetaWhatsAppConfigured() });
}

export async function POST(req: Request) {
  const actor = await getCareActor();
  if (!actor || !["DOCTOR", "PATIENT", "ADMIN"].includes(actor.role)) {
    return fail("Sign in required.", 403);
  }
  const err = guard(req, actor.id);
  if (err) return err;

  const parsed = requestSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Enter a valid phone number (10–15 digits).");
  }

  const { visitId, phone } = parsed.data;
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
          patient: { select: { fullName: true } },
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

  const origin =
    req.headers.get("origin") ||
    process.env.NEXT_PUBLIC_APP_URL?.trim() ||
    "https://med-predict.vercel.app";
  const verifyUrl = `${origin.replace(/\/$/, "")}/verify-prescription#${rx.code}`;
  const doc = (rx.document ?? {}) as Partial<SignedRxDocument>;
  const serial =
    doc._integrity?.serial ||
    `MPX-${rx.approvedAt.getUTCFullYear()}-${rx.code.slice(-8).toUpperCase()}`;

  try {
    const result = await sendPrescriptionWhatsApp({
      toPhone: phone,
      recipientName: rx.visit.patient.fullName,
      reference: rx.code.slice(-12),
      serial,
      verifyUrl,
    });

    await prisma.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: result.sent ? "RX_WHATSAPP_SENT" : "RX_WHATSAPP_LINK_CREATED",
        targetType: "PRESCRIPTION",
        targetId: rx.code.slice(-12),
        summary: result.sent
          ? `Sent privacy-safe WhatsApp alert via Meta Cloud API (${result.messageId ?? "ok"})`
          : "Generated zero-cost wa.me fallback link",
      },
    });

    return reply(result);
  } catch (e) {
    return fail(
      e instanceof Error ? e.message : "Could not prepare WhatsApp message.",
      400,
    );
  }
}
