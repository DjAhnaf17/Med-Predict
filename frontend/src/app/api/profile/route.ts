import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";

const profileUpdateSchema = z.object({
  fullName: z.string().trim().min(2, "Name must be at least 2 characters.").max(80),
  dateOfBirth: z
    .string()
    .trim()
    .optional()
    .nullable()
    .refine(
      (v) => !v || !Number.isNaN(Date.parse(v)),
      "Enter a valid date of birth."
    ),
  sex: z
    .enum(["Female", "Male", "Other", "Prefer not to say", ""])
    .optional()
    .nullable(),
  preExistingConditions: z.array(z.string().trim().min(1).max(60)).max(20),
  allergies: z.array(z.string().trim().min(1).max(60)).max(20),
});

export async function GET() {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }
  return NextResponse.json({
    fullName: user.fullName,
    email: user.email,
    patientProfile: user.patientProfile,
  });
}

export async function PATCH(request: NextRequest) {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  if (user.role === "DOCTOR") return NextResponse.json({error: "Contact your administrator to update your profile."}, {status: 403});
  const body = await request.json().catch(() => null);
  const parsed = profileUpdateSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "Invalid profile data." },
      { status: 400 }
    );
  }

  const { fullName, dateOfBirth, sex, preExistingConditions, allergies } =
    parsed.data;

  const parsedDob = dateOfBirth ? new Date(dateOfBirth) : null;
  const cleanSex = sex && sex.length > 0 ? sex : null;

  const [updatedUser, updatedProfile] = await prisma.$transaction([
    prisma.user.update({
      where: { id: user.id },
      data: { fullName },
      select: { fullName: true, email: true },
    }),
    prisma.patientProfile.upsert({
      where: { userId: user.id },
      create: {
        userId: user.id,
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

  return NextResponse.json({
    fullName: updatedUser.fullName,
    email: updatedUser.email,
    patientProfile: updatedProfile,
  });
}
