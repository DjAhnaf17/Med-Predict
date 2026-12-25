import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { logAdminAction, requireAdmin } from "@/lib/admin";
import { prisma } from "@/lib/prisma";

const statusSchema = z.object({
  status: z.enum(["PENDING", "CONFIRMED", "COMPLETED", "CANCELLED"]),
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
  const parsed = statusSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid status." }, { status: 400 });
  }

  const updated = await prisma.demoBooking.update({
    where: { id },
    data: { status: parsed.data.status },
    include: { user: { select: { fullName: true, email: true } } },
  });

  await logAdminAction({
    admin,
    action: "UPDATE_APPOINTMENT",
    targetType: "APPOINTMENT",
    targetId: id,
    summary: `Set ${updated.doctorName} slot for ${updated.user.fullName} to ${parsed.data.status}`,
  });

  return NextResponse.json({
    booking: {
      ...updated,
      patientName: updated.user.fullName,
      patientEmail: updated.user.email,
      scheduledFor: updated.scheduledFor.toISOString(),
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
  const existing = await prisma.demoBooking.findUnique({ where: { id } });
  if (existing) {
    await prisma.demoBooking.delete({ where: { id } });
    await logAdminAction({
      admin,
      action: "DELETE_APPOINTMENT",
      targetType: "APPOINTMENT",
      targetId: id,
      summary: `Deleted booking with ${existing.doctorName}`,
    });
  }
  return NextResponse.json({ success: true });
}
