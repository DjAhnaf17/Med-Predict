import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { prisma } from "@/lib/prisma";
import {
  hashActivationToken,
  maskEmail,
  safeEqualHex,
} from "@/lib/otp";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";

const activateSchema = z.object({
  id: z.string().trim().min(8).max(100),
  token: z.string().trim().min(20).max(200),
});

export async function POST(request: NextRequest) {
  try {
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`activate:${ip}`, 15, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Too many activation attempts. Please wait a minute and try again." },
        {
          status: 429,
          headers: { "Retry-After": String(rate.retryAfterSeconds) },
        }
      );
    }

    const body = await request.json().catch(() => null);
    const parsed = activateSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json(
        { error: "This activation link is invalid. Request a new link below." },
        { status: 400 }
      );
    }

    const { id, token } = parsed.data;
    const record = await prisma.emailOtp.findUnique({
      where: { id },
      select: {
        id: true,
        userId: true,
        email: true,
        codeHash: true,
        purpose: true,
        expiresAt: true,
        usedAt: true,
      },
    });

    if (!record || record.purpose !== "VERIFY_EMAIL") {
      return NextResponse.json(
        { error: "This activation link is invalid or has already been used." },
        { status: 400 }
      );
    }

    const expectedHash = hashActivationToken(record.email, token);
    if (!safeEqualHex(record.codeHash, expectedHash)) {
      return NextResponse.json(
        { error: "This activation link is invalid. Request a new link below." },
        { status: 400 }
      );
    }

    if (record.usedAt) {
      const user = await prisma.user.findUnique({
        where: { id: record.userId },
        select: { emailVerifiedAt: true, role: true },
      });
      if (user?.emailVerifiedAt) {
        return NextResponse.json({
          activated: true,
          alreadyActive: true,
          doctor: user.role === "DOCTOR",
          maskedEmail: maskEmail(record.email),
        });
      }
      return NextResponse.json(
        { error: "This activation link has already been used. Request a new one below." },
        { status: 410 }
      );
    }

    if (record.expiresAt.getTime() < Date.now()) {
      return NextResponse.json(
        { error: "This activation link has expired. Request a new one below." },
        { status: 410 }
      );
    }

    const now = new Date();
    const [activatedUser] = await prisma.$transaction([
      prisma.user.update({
        where: { id: record.userId },
        data: { emailVerifiedAt: now },
        select: { role: true },
      }),
      prisma.emailOtp.updateMany({
        where: {
          userId: record.userId,
          purpose: "VERIFY_EMAIL",
          usedAt: null,
        },
        data: { usedAt: now },
      }),
    ]);

    return NextResponse.json({
      activated: true,
      alreadyActive: false,
      doctor: activatedUser.role === "DOCTOR",
      maskedEmail: maskEmail(record.email),
    });
  } catch (error) {
    console.error("[auth/activate] Unexpected error:", error);
    return NextResponse.json(
      { error: "Unable to activate your account right now. Please try again." },
      { status: 500 }
    );
  }
}
