import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import { prisma } from "@/lib/prisma";

const revokeSchema = z.object({
  visitId: z.string().trim().min(1).max(100),
  reason: z.string().trim().min(3).max(300),
});

export async function POST(req: Request) {
  const actor = await getCareActor();
  if (!actor || !["DOCTOR", "ADMIN"].includes(actor.role)) {
    return fail("Doctor or Admin access required.", 403);
  }
  const err = guard(req, actor.id);
  if (err) return err;

  const parsed = revokeSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Provide a valid visitId and revocation reason (min 3 characters).");
  }

  const { visitId, reason } = parsed.data;
  const rx = await prisma.prescription.findUnique({
    where: { visitId },
    select: {
      visitId: true,
      code: true,
      visit: { select: { doctorId: true } },
    },
  });

  if (!rx) return fail("Prescription not found.", 404);
  if (actor.role === "DOCTOR" && rx.visit.doctorId !== actor.id) {
    return fail("You can only revoke prescriptions you issued.", 403);
  }

  const existing = await prisma.adminAuditLog.findFirst({
    where: {
      action: "PRESCRIPTION_REVOKED",
      targetType: "PRESCRIPTION",
      targetId: rx.code.slice(-12),
    },
    select: { id: true },
  });
  if (existing) {
    return reply({ ok: true, alreadyRevoked: true });
  }

  await prisma.adminAuditLog.create({
    data: {
      actorId: actor.id,
      actorEmail: actor.email,
      action: "PRESCRIPTION_REVOKED",
      targetType: "PRESCRIPTION",
      targetId: rx.code.slice(-12),
      summary: reason,
    },
  });

  return reply({ ok: true, revoked: true, reference: rx.code.slice(-12) });
}
