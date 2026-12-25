import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";

const createBookingSchema = z.object({
  doctorId: z.string().trim().min(1).max(60),
  doctorName: z.string().trim().min(2).max(100),
  specialty: z.string().trim().min(2).max(100),
  clinic: z.string().trim().min(2).max(140),
  area: z.string().trim().min(2).max(120),
  phone: z.string().trim().min(5).max(40),
  scheduledFor: z
    .string()
    .trim()
    .refine((v) => !Number.isNaN(Date.parse(v)), "Select a valid date & time."),
  reason: z.string().trim().max(500).optional().default(""),
});

export async function GET() {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  const rows = await prisma.demoBooking.findMany({
    where: { userId: user.id },
    orderBy: { scheduledFor: "asc" },
  });

  return NextResponse.json({
    bookings: rows.map((r) => ({
      ...r,
      scheduledFor: r.scheduledFor.toISOString(),
      createdAt: r.createdAt.toISOString(),
    })),
  });
}

export async function POST(request: NextRequest) {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  const body = await request.json().catch(() => null);
  const parsed = createBookingSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "Invalid booking details." },
      { status: 400 }
    );
  }

  const created = await prisma.demoBooking.create({
    data: {
      userId: user.id,
      doctorId: parsed.data.doctorId,
      doctorName: parsed.data.doctorName,
      specialty: parsed.data.specialty,
      clinic: parsed.data.clinic,
      area: parsed.data.area,
      phone: parsed.data.phone,
      scheduledFor: new Date(parsed.data.scheduledFor),
      reason: parsed.data.reason,
      status: "PENDING",
    },
  });

  return NextResponse.json(
    {
      booking: {
        ...created,
        scheduledFor: created.scheduledFor.toISOString(),
        createdAt: created.createdAt.toISOString(),
      },
    },
    { status: 201 }
  );
}
