import { Suspense } from "react";
import type { Metadata } from "next";
import Link from "next/link";
import { redirect } from "next/navigation";
import { ShieldAlert } from "lucide-react";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import {
  AdminClient,
  type AdminAuditItem,
  type AdminBooking,
  type AdminPatient,
  type AdminReport,
} from "@/components/AdminClient";

export const metadata: Metadata = {
  title: "Admin Panel",
  description: "Manage patients, reports, appointments, and audit logs.",
};

function safeParseArray<T>(raw: string | null | undefined): T[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function AdminLoading() {
  return (
    <div className="med-page-bg min-h-screen w-full p-4 sm:p-6 lg:p-8">
      <div className="med-shell mx-auto h-[calc(100vh-4rem)] max-w-[1360px] animate-pulse rounded-[28px] bg-white" />
    </div>
  );
}

async function AdminContent() {
  const user = await getCurrentUser();
  if (!user) {
    redirect("/login?next=/admin");
  }

  if (user.role !== "ADMIN") {
    return (
      <div className="med-page-bg flex min-h-screen items-center justify-center p-4">
        <div className="med-shell max-w-md rounded-3xl p-8 text-center">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-[#fef1ee] text-[#d14d35]">
            <ShieldAlert className="h-7 w-7" />
          </div>
          <h1 className="mt-4 text-xl font-bold text-[#0f2544]">
            Admin access required
          </h1>
          <p className="mt-2 text-sm text-[#5a6b84]">
            Your account ({user.email}) is signed in as{" "}
            <strong>{user.role}</strong>. Ask an administrator to grant access.
          </p>
          <Link
            href="/dashboard"
            className="mt-6 inline-flex h-10 items-center justify-center rounded-xl bg-[#1246c8] px-5 text-xs font-semibold text-white hover:bg-[#0e38a4]"
          >
            Back to Dashboard
          </Link>
        </div>
      </div>
    );
  }

  const [users, bookingRows, auditRows] = await Promise.all([
    prisma.user.findMany({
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
    }),
    prisma.demoBooking.findMany({
      orderBy: { scheduledFor: "asc" },
      include: { user: { select: { fullName: true, email: true } } },
    }),
    prisma.adminAuditLog.findMany({
      orderBy: { createdAt: "desc" },
      take: 100,
    }),
  ]);

  const initialPatients: AdminPatient[] = users.map((u) => ({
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

  const initialReports: AdminReport[] = users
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

  const initialBookings: AdminBooking[] = bookingRows.map((b) => ({
    id: b.id,
    doctorId: b.doctorId,
    doctorName: b.doctorName,
    specialty: b.specialty,
    area: b.area,
    phone: b.phone,
    scheduledFor: b.scheduledFor.toISOString(),
    reason: b.reason,
    status: b.status,
    patientName: b.user.fullName,
    patientEmail: b.user.email,
  }));

  const initialAuditLogs: AdminAuditItem[] = auditRows.map((l) => ({
    id: l.id,
    actorEmail: l.actorEmail,
    action: l.action,
    targetType: l.targetType,
    targetId: l.targetId,
    summary: l.summary,
    createdAt: l.createdAt.toISOString(),
  }));

  return (
    <AdminClient
      adminName={user.fullName}
      adminEmail={user.email}
      initialPatients={initialPatients}
      initialReports={initialReports}
      initialBookings={initialBookings}
      initialAuditLogs={initialAuditLogs}
    />
  );
}

export default function AdminPage() {
  return (
    <Suspense fallback={<AdminLoading />}>
      <AdminContent />
    </Suspense>
  );
}
