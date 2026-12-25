import { NextRequest, NextResponse } from "next/server";
import { requireAdmin } from "@/lib/admin";
import { prisma } from "@/lib/prisma";

function csvCell(value: unknown): string {
  const str = String(value ?? "");
  const escaped = str.replace(/"/g, '""');
  return `"${escaped}"`;
}

export async function GET(request: NextRequest) {
  const admin = await requireAdmin();
  if (!admin) {
    return NextResponse.json(
      { error: "Admin access required." },
      { status: 403 }
    );
  }

  const type = request.nextUrl.searchParams.get("type") === "patients"
    ? "patients"
    : "reports";

  if (type === "patients") {
    const users = await prisma.user.findMany({
      orderBy: { createdAt: "desc" },
      include: {
        patientProfile: true,
        _count: { select: { symptomChecks: true } },
      },
    });
    const header = [
      "ID",
      "Full Name",
      "Email",
      "Role",
      "Sex",
      "DOB",
      "Conditions",
      "Allergies",
      "Reports",
      "Joined",
    ];
    const rows = users.map((u) => [
      u.id,
      u.fullName,
      u.email,
      u.role,
      u.patientProfile?.sex ?? "",
      u.patientProfile?.dateOfBirth
        ? u.patientProfile.dateOfBirth.toISOString().slice(0, 10)
        : "",
      u.patientProfile?.preExistingConditions ?? "",
      u.patientProfile?.allergies ?? "",
      u._count.symptomChecks,
      u.createdAt.toISOString().slice(0, 10),
    ]);
    const csv = [header, ...rows]
      .map((row) => row.map(csvCell).join(","))
      .join("\n");

    return new NextResponse(csv, {
      status: 200,
      headers: {
        "Content-Type": "text/csv; charset=utf-8",
        "Content-Disposition": 'attachment; filename="med-predict-patients.csv"',
      },
    });
  }

  const reports = await prisma.symptomCheck.findMany({
    orderBy: { createdAt: "desc" },
    include: { user: { select: { fullName: true, email: true } } },
  });
  const header = [
    "Report ID",
    "Patient Name",
    "Patient Email",
    "Top Condition",
    "Severity",
    "Emergency",
    "Symptoms",
    "Notes",
    "Created At",
  ];
  const rows = reports.map((r) => [
    r.id,
    r.user.fullName,
    r.user.email,
    r.topCondition,
    r.severity,
    r.isEmergency ? "YES" : "NO",
    r.symptoms,
    r.notes,
    r.createdAt.toISOString(),
  ]);
  const csv = [header, ...rows]
    .map((row) => row.map(csvCell).join(","))
    .join("\n");

  return new NextResponse(csv, {
    status: 200,
    headers: {
      "Content-Type": "text/csv; charset=utf-8",
      "Content-Disposition": 'attachment; filename="med-predict-reports.csv"',
    },
  });
}
