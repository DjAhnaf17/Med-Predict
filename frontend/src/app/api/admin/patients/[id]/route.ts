import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { logAdminAction, requireAdmin } from "@/lib/admin";
import { prisma } from "@/lib/prisma";

const updatePatientSchema = z.object({
  fullName: z.string().trim().min(2).max(80),
  role: z.enum(["PATIENT", "ADMIN", "DOCTOR"]).optional(),
  specialty: z.string().trim().min(2).max(80).nullish(),
  dateOfBirth: z
    .string()
    .trim()
    .nullable()
    .optional()
    .refine((v) => !v || !Number.isNaN(Date.parse(v)), "Invalid date of birth."),
  sex: z
    .enum(["Female", "Male", "Other", "Prefer not to say", ""])
    .nullable()
    .optional(),
  preExistingConditions: z.array(z.string().trim().min(1).max(60)).max(20),
  allergies: z.array(z.string().trim().min(1).max(60)).max(20),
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
  const parsed = updatePatientSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "Invalid patient data." },
      { status: 400 }
    );
  }

  const existing = await prisma.user.findUnique({
    where: { id },
    select: { id: true, role: true },
  });
  if (!existing) {
    return NextResponse.json({ error: "Patient not found." }, { status: 404 });
  }

  const {
    fullName,
    role,
    dateOfBirth,
    sex,
    preExistingConditions,
    allergies,
  } = parsed.data;

  // Prevent accidentally removing own admin privileges
  const nextRole =
    id === admin.id ? "ADMIN" : role ?? existing.role;

  const specialty = nextRole === "DOCTOR" ? parsed.data.specialty : null;
  if (nextRole === "DOCTOR" && !specialty) {
    return NextResponse.json({error: "Enter the verified specialty."}, {status: 400});
  }
  const parsedDob = dateOfBirth ? new Date(dateOfBirth) : null;
  const cleanSex = sex && sex.length > 0 ? sex : null;

  const [updatedUser, updatedProfile] = await prisma.$transaction([
    prisma.user.update({
      where: { id },
      data: { fullName, role: nextRole, specialty,
        ...(existing.role !== nextRole && {sessions: {deleteMany: {}}}) },
      select: {
        id: true,
        email: true,
        fullName: true,
        role: true,
        specialty: true,
        consentAt: true,
        createdAt: true,
      },
    }),
    prisma.patientProfile.upsert({
      where: { userId: id },
      create: {
        userId: id,
        dateOfBirth: parsedDob,
        sex: cleanSex,
        preExistingConditions: JSON.stringify(preExistingConditions),
        allergies: JSON.stringify(allergies),
      },
      update: {
        dateOfBirth: parsedDob,
        sex: cleanSex,
        preExistingConditions: JSON.stringify(preExistingConditions),
        allergies: JSON.stringify(allergies),
      },
      select: {
        id: true,
        dateOfBirth: true,
        sex: true,
        preExistingConditions: true,
        allergies: true,
      },
    }),
  ]);

  await logAdminAction({
    admin,
    action: "UPDATE_PATIENT",
    targetType: "PATIENT",
    targetId: id,
    summary: `Updated patient "${updatedUser.fullName}" (role: ${updatedUser.role})`,
  });

  return NextResponse.json({
    patient: {
      ...updatedUser,
      consentAt: updatedUser.consentAt
        ? updatedUser.consentAt.toISOString()
        : null,
      createdAt: updatedUser.createdAt.toISOString(),
      patientProfile: {
        id: updatedProfile.id,
        dateOfBirth: updatedProfile.dateOfBirth
          ? updatedProfile.dateOfBirth.toISOString()
          : null,
        sex: updatedProfile.sex,
        preExistingConditions,
        allergies,
      },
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
  if (id === admin.id) {
    return NextResponse.json(
      { error: "You cannot delete your own active admin account." },
      { status: 400 }
    );
  }

  const target = await prisma.user.findUnique({
    where: { id },
    select: { fullName: true, email: true },
  });
  await prisma.user.deleteMany({ where: { id } });
  if (target) {
    await logAdminAction({
      admin,
      action: "DELETE_PATIENT",
      targetType: "PATIENT",
      targetId: id,
      summary: `Deleted patient "${target.fullName}" (${target.email})`,
    });
  }
  return NextResponse.json({ success: true });
}
