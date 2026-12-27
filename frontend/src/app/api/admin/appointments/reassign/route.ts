import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { atomic, fail, guard, notify, reply } from "@/lib/care";

const reassignSchema = z.object({
  appointmentId: z.string().trim().min(1).max(100),
  targetDoctorId: z.string().trim().min(1).max(100),
  reason: z.string().trim().max(240).optional(),
});

export async function POST(req: Request) {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);
  const err = guard(req, actor.id);
  if (err) return err;

  const parsed = reassignSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Select an appointment and a verified target doctor.");
  }

  const { appointmentId, targetDoctorId, reason } = parsed.data;

  return atomic(async (tx) => {
    const visit = await tx.appointment.findUnique({
      where: { id: appointmentId },
      select: {
        id: true,
        doctorId: true,
        patientId: true,
        startsAt: true,
        duration: true,
        status: true,
      },
    });
    if (!visit) return fail("Appointment not found.", 404);
    if (!["PENDING", "ACCEPTED"].includes(visit.status)) {
      return fail("Only pending or accepted appointments can be reassigned.", 409);
    }
    if (visit.doctorId === targetDoctorId) {
      return fail("Appointment is already assigned to this doctor.", 409);
    }

    const targetDoc = await tx.user.findFirst({
      where: {
        id: targetDoctorId,
        role: "DOCTOR",
        credential: { is: { status: "VERIFIED" } },
      },
      select: { id: true, fullName: true },
    });
    if (!targetDoc) {
      return fail("Target doctor must be verified and active.", 409);
    }

    const endMs = visit.startsAt.getTime() + visit.duration * 60_000;
    const nearbyVisits = await tx.appointment.findMany({
      where: {
        doctorId: targetDoctorId,
        status: { in: ["PENDING", "ACCEPTED"] },
        startsAt: {
          gte: new Date(visit.startsAt.getTime() - 120 * 60_000),
          lte: new Date(endMs + 120 * 60_000),
        },
      },
      select: { startsAt: true, duration: true },
    });

    const hasConflict = nearbyVisits.some((existing) => {
      const aStart = existing.startsAt.getTime();
      const aEnd = aStart + existing.duration * 60_000;
      return aStart < endMs && visit.startsAt.getTime() < aEnd;
    });
    if (hasConflict) {
      return fail("Target doctor already has a conflicting appointment at that time.", 409);
    }

    const previousDoctorId = visit.doctorId;
    await tx.appointment.update({
      where: { id: appointmentId },
      data: { doctorId: targetDoctorId },
    });

    await tx.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: "APPOINTMENT_REASSIGNED",
        targetType: "APPOINTMENT",
        targetId: appointmentId,
        summary: `Reassigned to ${targetDoc.fullName}${reason ? ` (${reason})` : ""}`,
      },
    });

    const key = `reassign-${Date.now()}`;
    await Promise.all([
      notify(tx, previousDoctorId, "Appointment reassigned to another doctor", key, appointmentId),
      notify(tx, targetDoctorId, "New appointment assigned by Admin", key, appointmentId),
      notify(tx, visit.patientId, `Appointment reassigned to ${targetDoc.fullName}`, key, appointmentId),
    ]);

    return reply({
      ok: true,
      message: `Appointment reassigned to ${targetDoc.fullName}.`,
    });
  });
}
