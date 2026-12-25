import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { logAdminAction, requireAdmin } from "@/lib/admin";
import { prisma } from "@/lib/prisma";

const updateReportSchema = z.object({
  topCondition: z.string().trim().min(1, "Condition is required.").max(120),
  severity: z.enum(["routine", "mild", "moderate", "urgent"]),
  notes: z.string().trim().max(1000).optional().default(""),
  symptoms: z.array(z.string().trim().min(1).max(80)).min(1).max(30),
  isEmergency: z.boolean().optional().default(false),
  emergencyReason: z.string().trim().max(500).nullable().optional(),
});

export async function PATCH(
  request: NextRequest,
  context: { params: Promise<{ id: string }> }
) {
  const admin = await requireAdmin();
  if (!admin) {
    return NextResponse.json(
      { error: "Admin access required." },
      { status: 403 }
    );
  }

  const { id } = await context.params;
  const body = await request.json().catch(() => null);
  const parsed = updateReportSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "Invalid report data." },
      { status: 400 }
    );
  }

  const existing = await prisma.symptomCheck.findUnique({
    where: { id },
    select: { id: true },
  });
  if (!existing) {
    return NextResponse.json({ error: "Report not found." }, { status: 404 });
  }

  const {
    topCondition,
    severity,
    notes,
    symptoms,
    isEmergency,
    emergencyReason,
  } = parsed.data;

  const updated = await prisma.symptomCheck.update({
    where: { id },
    data: {
      topCondition,
      severity,
      notes,
      symptoms: JSON.stringify(symptoms),
      isEmergency,
      emergencyReason: isEmergency ? emergencyReason || null : null,
    },
    include: {
      user: { select: { fullName: true, email: true } },
    },
  });

  let predictions: { disease: string; probability: number }[] = [];
  try {
    predictions = JSON.parse(updated.predictions);
  } catch {}

  await logAdminAction({
    admin,
    action: "UPDATE_REPORT",
    targetType: "REPORT",
    targetId: id,
    summary: `Edited report for ${updated.user.fullName}: ${updated.topCondition} (${updated.severity})`,
  });

  return NextResponse.json({
    report: {
      id: updated.id,
      userId: updated.userId,
      patientName: updated.user.fullName,
      patientEmail: updated.user.email,
      symptoms,
      notes: updated.notes,
      severity: updated.severity,
      topCondition: updated.topCondition,
      predictions,
      isEmergency: updated.isEmergency,
      emergencyReason: updated.emergencyReason,
      createdAt: updated.createdAt.toISOString(),
    },
  });
}

export async function DELETE(
  _request: NextRequest,
  context: { params: Promise<{ id: string }> }
) {
  const admin = await requireAdmin();
  if (!admin) {
    return NextResponse.json(
      { error: "Admin access required." },
      { status: 403 }
    );
  }

  const { id } = await context.params;
  const target = await prisma.symptomCheck.findUnique({
    where: { id },
    include: { user: { select: { fullName: true } } },
  });
  await prisma.symptomCheck.deleteMany({ where: { id } });
  if (target) {
    await logAdminAction({
      admin,
      action: "DELETE_REPORT",
      targetType: "REPORT",
      targetId: id,
      summary: `Deleted report "${target.topCondition}" for ${target.user.fullName}`,
    });
  }
  return NextResponse.json({ success: true });
}
