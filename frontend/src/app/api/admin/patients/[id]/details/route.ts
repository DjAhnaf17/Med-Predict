import { getCareActor } from "@/lib/auth";
import { fail, reply } from "@/lib/care";
import { prisma } from "@/lib/prisma";
import type { SignedRxDocument } from "@/lib/rx-signing";

function safeParseArray<T>(raw: string | null | undefined): T[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as T[]) : [];
  } catch {
    return [];
  }
}

export async function GET(
  _req: Request,
  context: { params: Promise<{ id: string }> },
) {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);

  const { id } = await context.params;
  if (!id || id.length > 100) return fail("Invalid patient ID.", 400);

  const user = await prisma.user.findUnique({
    where: { id },
    select: {
      id: true,
      email: true,
      fullName: true,
      role: true,
      specialty: true,
      emailVerifiedAt: true,
      consentAt: true,
      createdAt: true,
      patientProfile: {
        select: {
          id: true,
          dateOfBirth: true,
          sex: true,
          preExistingConditions: true,
          allergies: true,
        },
      },
      sessions: {
        where: { expiresAt: { gt: new Date() } },
        select: { id: true },
      },
      symptomChecks: {
        orderBy: { createdAt: "desc" },
        take: 30,
        select: {
          id: true,
          symptoms: true,
          notes: true,
          severity: true,
          topCondition: true,
          isEmergency: true,
          emergencyReason: true,
          createdAt: true,
        },
      },
      visits: {
        orderBy: { startsAt: "desc" },
        take: 30,
        select: {
          id: true,
          startsAt: true,
          duration: true,
          status: true,
          doctor: { select: { fullName: true, specialty: true } },
          prescription: {
            select: { code: true, approvedAt: true, document: true },
          },
        },
      },
      demoBookings: {
        orderBy: { scheduledFor: "desc" },
        take: 20,
        select: {
          id: true,
          doctorName: true,
          specialty: true,
          area: true,
          scheduledFor: true,
          status: true,
          reason: true,
        },
      },
    },
  });

  if (!user) return fail("Patient not found.", 404);

  const rxRefs = user.visits
    .map((v) => v.prescription?.code.slice(-12))
    .filter((ref): ref is string => Boolean(ref));

  const [revokedLogs, accountStatusLog] = await Promise.all([
    rxRefs.length > 0
      ? prisma.adminAuditLog.findMany({
          where: {
            action: "PRESCRIPTION_REVOKED",
            targetType: "PRESCRIPTION",
            targetId: { in: rxRefs },
          },
          select: { targetId: true, createdAt: true },
        })
      : Promise.resolve([]),
    prisma.adminAuditLog.findFirst({
      where: {
        targetType: "USER",
        targetId: user.id,
        action: { in: ["USER_SUSPENDED", "USER_RESTORED"] },
      },
      orderBy: { createdAt: "desc" },
      select: { action: true, summary: true, createdAt: true },
    }),
  ]);

  const revokedSet = new Set(revokedLogs.map((l) => l.targetId));

  return reply({
    patient: {
      id: user.id,
      email: user.email,
      fullName: user.fullName,
      role: user.role,
      specialty: user.specialty,
      emailVerifiedAt: user.emailVerifiedAt?.toISOString() ?? null,
      consentAt: user.consentAt?.toISOString() ?? null,
      createdAt: user.createdAt.toISOString(),
      activeSessionCount: user.sessions.length,
      suspended: accountStatusLog?.action === "USER_SUSPENDED",
      suspensionNote:
        accountStatusLog?.action === "USER_SUSPENDED"
          ? accountStatusLog.summary
          : null,
      patientProfile: user.patientProfile
        ? {
            id: user.patientProfile.id,
            dateOfBirth: user.patientProfile.dateOfBirth?.toISOString() ?? null,
            sex: user.patientProfile.sex,
            preExistingConditions: safeParseArray<string>(
              user.patientProfile.preExistingConditions,
            ),
            allergies: safeParseArray<string>(user.patientProfile.allergies),
          }
        : null,
    },
    symptomChecks: user.symptomChecks.map((c) => ({
      id: c.id,
      symptoms: safeParseArray<string>(c.symptoms),
      notes: c.notes,
      severity: c.severity,
      topCondition: c.topCondition,
      isEmergency: c.isEmergency,
      emergencyReason: c.emergencyReason,
      createdAt: c.createdAt.toISOString(),
    })),
    visits: user.visits.map((v) => {
      const rx = v.prescription;
      const doc = (rx?.document ?? {}) as Partial<SignedRxDocument>;
      const ref = rx ? rx.code.slice(-12) : null;
      return {
        id: v.id,
        startsAt: v.startsAt.toISOString(),
        duration: v.duration,
        status: v.status,
        doctorName: v.doctor.fullName,
        doctorSpecialty: v.doctor.specialty,
        prescription: rx
          ? {
              code: rx.code,
              reference: ref!,
              serial:
                doc._integrity?.serial ||
                `MPX-${rx.approvedAt.getUTCFullYear()}-${rx.code.slice(-8).toUpperCase()}`,
              approvedAt: rx.approvedAt.toISOString(),
              revoked: ref ? revokedSet.has(ref) : false,
            }
          : null,
      };
    }),
    demoBookings: user.demoBookings.map((b) => ({
      id: b.id,
      doctorName: b.doctorName,
      specialty: b.specialty,
      area: b.area,
      scheduledFor: b.scheduledFor.toISOString(),
      status: b.status,
      reason: b.reason,
    })),
  });
}
