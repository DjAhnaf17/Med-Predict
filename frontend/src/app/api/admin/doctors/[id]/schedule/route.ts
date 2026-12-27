import { getCareActor } from "@/lib/auth";
import { fail, reply } from "@/lib/care";
import { prisma } from "@/lib/prisma";

export async function GET(
  _req: Request,
  context: { params: Promise<{ id: string }> },
) {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);

  const { id } = await context.params;
  if (!id || id.length > 100) return fail("Invalid doctor ID.", 400);

  const now = new Date();
  const [slots, appointments] = await Promise.all([
    prisma.doctorSlot.findMany({
      where: { doctorId: id, startsAt: { gte: now } },
      orderBy: { startsAt: "asc" },
      take: 20,
      select: { id: true, startsAt: true, duration: true },
    }),
    prisma.appointment.findMany({
      where: {
        doctorId: id,
        status: { in: ["PENDING", "ACCEPTED"] },
      },
      orderBy: { startsAt: "asc" },
      take: 25,
      select: {
        id: true,
        startsAt: true,
        duration: true,
        status: true,
        patient: { select: { fullName: true, email: true } },
        report: { select: { topCondition: true, severity: true } },
      },
    }),
  ]);

  return reply({
    slots: slots.map((s) => ({
      id: s.id,
      startsAt: s.startsAt.toISOString(),
      duration: s.duration,
    })),
    appointments: appointments.map((a) => ({
      id: a.id,
      startsAt: a.startsAt.toISOString(),
      duration: a.duration,
      status: a.status,
      patientName: a.patient.fullName,
      patientEmail: a.patient.email,
      topCondition: a.report?.topCondition ?? null,
      severity: a.report?.severity ?? null,
    })),
  });
}
