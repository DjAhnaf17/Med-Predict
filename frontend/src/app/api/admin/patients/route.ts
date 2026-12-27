import { NextResponse } from "next/server";
import { requireAdmin } from "@/lib/admin";
import { prisma } from "@/lib/prisma";

function safeParseArray<T>(raw: string | null | undefined): T[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export async function GET() {
  const admin = await requireAdmin();
  if (!admin) {
    return NextResponse.json(
      { error: "Admin access required." },
      { status: 403 }
    );
  }

  const users = await prisma.user.findMany({
    orderBy: { createdAt: "desc" },
    select: {
      id: true,
      email: true,
      fullName: true,
      role: true,
      specialty: true,
      emailVerifiedAt: true,
      consentAt: true,
      createdAt: true,
      _count: { select: { demoBookings: true, visits: true } },
      patientProfile: {
        select: {
          id: true,
          dateOfBirth: true,
          sex: true,
          preExistingConditions: true,
          allergies: true,
        },
      },
      symptomChecks: {
        orderBy: { createdAt: "desc" },
        select: {
          id: true,
          userId: true,
          symptoms: true,
          notes: true,
          severity: true,
          topCondition: true,
          predictions: true,
          isEmergency: true,
          emergencyReason: true,
          createdAt: true,
        },
      },
    },
  });

  const patients = users.map((u) => ({
    id: u.id,
    email: u.email,
    fullName: u.fullName,
    role: u.role,
    specialty: u.specialty,
    emailVerifiedAt: u.emailVerifiedAt ? u.emailVerifiedAt.toISOString() : null,
    consentAt: u.consentAt ? u.consentAt.toISOString() : null,
    createdAt: u.createdAt.toISOString(),
    hasEmergency: u.symptomChecks.some((c) => c.isEmergency || c.severity === "urgent"),
    latestSeverity: u.symptomChecks[0]?.severity ?? null,
    bookingCount: u._count.demoBookings + u._count.visits,
    patientProfile: u.patientProfile
      ? {
          id: u.patientProfile.id,
          dateOfBirth: u.patientProfile.dateOfBirth
            ? u.patientProfile.dateOfBirth.toISOString()
            : null,
          sex: u.patientProfile.sex,
          preExistingConditions: safeParseArray<string>(
            u.patientProfile.preExistingConditions
          ),
          allergies: safeParseArray<string>(u.patientProfile.allergies),
        }
      : null,
    reportCount: u.symptomChecks.length,
  }));

  const reports = users
    .flatMap((u) =>
      u.symptomChecks.map((c) => ({
        id: c.id,
        userId: u.id,
        patientName: u.fullName,
        patientEmail: u.email,
        symptoms: safeParseArray<string>(c.symptoms),
        notes: c.notes,
        severity: c.severity,
        topCondition: c.topCondition,
        predictions: safeParseArray<{ disease: string; probability: number }>(
          c.predictions
        ),
        isEmergency: c.isEmergency,
        emergencyReason: c.emergencyReason,
        createdAt: c.createdAt.toISOString(),
      }))
    )
    .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));

  return NextResponse.json({ patients, reports });
}
