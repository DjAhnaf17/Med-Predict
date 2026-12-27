import { Suspense } from "react";
import type { Metadata } from "next";
import { redirect } from "next/navigation";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import { DashboardClient } from "@/components/DashboardClient";
import type { SavedSymptomCheck } from "@/components/SymptomCheckPanel";

export const metadata: Metadata = {
  title: "Dashboard",
  description: "Your Med-Predict dashboard.",
};

function DashboardLoading() {
  return (
    <div className="med-page-bg min-h-screen w-full p-4 sm:p-6 lg:p-8">
      <div className="med-shell mx-auto grid min-h-[calc(100vh-4rem)] max-w-[1360px] animate-pulse grid-cols-1 overflow-hidden rounded-[28px] lg:grid-cols-[228px_1fr]">
        <div className="hidden bg-[#f6f8fc] lg:block" />
        <div className="space-y-5 p-6">
          <div className="h-14 rounded-2xl bg-[#f5f7fc]" />
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div className="h-28 rounded-2xl bg-[#eff4ff]" />
            <div className="h-28 rounded-2xl bg-[#eff4ff]" />
            <div className="h-28 rounded-2xl bg-[#eff4ff]" />
          </div>
          <div className="h-72 rounded-2xl bg-[#f7f9fe]" />
        </div>
      </div>
    </div>
  );
}

function parseCheck(row: {
  id: string;
  symptoms: string;
  notes: string;
  severity: string;
  topCondition: string;
  predictions: string;
  isEmergency: boolean;
  emergencyReason: string | null;
  createdAt: Date;
}): SavedSymptomCheck {
  let symptoms: string[] = [];
  let predictions: { disease: string; probability: number }[] = [];
  try {
    symptoms = JSON.parse(row.symptoms);
  } catch {}
  try {
    predictions = JSON.parse(row.predictions);
  } catch {}

  return {
    id: row.id,
    symptoms,
    notes: row.notes,
    severity: row.severity,
    topCondition: row.topCondition,
    predictions,
    isEmergency: row.isEmergency,
    emergencyReason: row.emergencyReason,
    createdAt: row.createdAt.toISOString(),
  };
}

async function DashboardContent() {
  const user = await getCurrentUser();
  if (!user) {
    redirect("/login");
  }

  const clinician = user.role === "DOCTOR"
    ? await prisma.user.findUnique({where: {id: user.id}, select: {specialty: true}})
    : null;

  const savedChecks = await prisma.symptomCheck.findMany({
    where: { userId: user.id },
    orderBy: { createdAt: "desc" },
    take: 50,
  });

  return (
    <DashboardClient
      initialUser={{
        id: user.id,
        email: user.email,
        fullName: user.fullName,
        role: user.role,
        specialty: clinician?.specialty,
        illustrated: user.role==="DOCTOR" && user.id===process.env.DOCTOR_AVATAR_ID,
        consentAt: user.consentAt ? user.consentAt.toISOString() : null,
        createdAt: user.createdAt.toISOString(),
        patientProfile: user.patientProfile
          ? {
              id: user.patientProfile.id,
              dateOfBirth: user.patientProfile.dateOfBirth
                ? user.patientProfile.dateOfBirth.toISOString()
                : null,
              sex: user.patientProfile.sex,
              preExistingConditions: user.patientProfile.preExistingConditions,
              allergies: user.patientProfile.allergies,
            }
          : null,
      }}
      initialChecks={savedChecks.map(parseCheck)}
    />
  );
}

export default function DashboardPage() {
  return (
    <Suspense fallback={<DashboardLoading />}>
      <DashboardContent />
    </Suspense>
  );
}
