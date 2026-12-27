import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { atomic, fail, guard, notify, reply } from "@/lib/care";

const patchSchema = z.object({
  specialty: z.string().trim().min(2).max(100).optional(),
  authority: z.string().trim().min(2).max(120).optional(),
  registration: z.string().trim().min(2).max(120).optional(),
  status: z.enum(["PENDING", "VERIFIED", "REJECTED", "SUSPENDED"]).optional(),
  reason: z.string().trim().max(260).optional(),
});

export async function PATCH(
  req: Request,
  context: { params: Promise<{ id: string }> },
) {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);
  const err = guard(req, actor.id);
  if (err) return err;

  const { id } = await context.params;
  if (!id || id.length > 100) return fail("Invalid doctor ID.", 400);

  const parsed = patchSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Check doctor update fields.");
  }

  const input = parsed.data;
  if (
    (input.status === "REJECTED" || input.status === "SUSPENDED") &&
    (!input.reason || input.reason.trim().length < 3)
  ) {
    return fail("Provide a brief reason (min 3 characters) when rejecting or suspending.");
  }

  return atomic(async (tx) => {
    const doc = await tx.user.findFirst({
      where: { id, role: "DOCTOR" },
      select: {
        id: true,
        fullName: true,
        specialty: true,
        credential: { select: { authority: true, registration: true, status: true } },
      },
    });
    if (!doc) return fail("Doctor not found.", 404);

    if (input.specialty) {
      await tx.user.update({
        where: { id },
        data: { specialty: input.specialty },
      });
    }

    if (input.status || input.authority || input.registration) {
      const nextAuthority = (
        input.authority ||
        doc.credential?.authority ||
        "DEMO"
      ).toUpperCase();
      const nextRegistration = (
        input.registration ||
        doc.credential?.registration ||
        `PENDING-${id.slice(-6).toUpperCase()}`
      ).toUpperCase();
      const nextStatus = input.status || doc.credential?.status || "PENDING";

      await tx.doctorCredential.upsert({
        where: { userId: id },
        create: {
          userId: id,
          authority: nextAuthority,
          registration: nextRegistration,
          evidence: "Managed by Admin",
          status: nextStatus,
          reviewedBy: actor.id,
        },
        update: {
          authority: nextAuthority,
          registration: nextRegistration,
          status: nextStatus,
          reviewedBy: actor.id,
        },
      });
    }

    if (input.status === "SUSPENDED") {
      await tx.session.deleteMany({ where: { userId: id } });
    }

    const summary = [
      input.status ? `Status -> ${input.status}` : null,
      input.specialty ? `Specialty -> ${input.specialty}` : null,
      input.registration ? `Reg -> ${input.registration.toUpperCase()}` : null,
      input.reason ? `Reason: ${input.reason}` : null,
    ]
      .filter(Boolean)
      .join(" | ");

    await tx.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: input.status ? `DOCTOR_${input.status}` : "DOCTOR_UPDATED",
        targetType: "DOCTOR",
        targetId: id,
        summary: summary || `Updated ${doc.fullName}`,
      },
    });

    await notify(
      tx,
      id,
      input.status
        ? `Doctor credential updated: ${input.status}`
        : "Doctor profile updated by Admin",
      `${Date.now()}`,
    );

    return reply({ ok: true, message: "Doctor record updated." });
  });
}
