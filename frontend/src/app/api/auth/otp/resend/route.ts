import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import {
  ACTIVATION_OTP_TTL_MINUTES,
  generateOtpCode,
  hashOtpCode,
  OTP_RESEND_COOLDOWN_SECONDS,
  OTP_TTL_MINUTES,
  sendLoginOtpEmail,
  type OtpPurpose,
} from "@/lib/otp";
import { prisma } from "@/lib/prisma";

const resendSchema = z.object({
  challengeId: z.string().trim().min(1),
});

export async function POST(request: NextRequest) {
  try {
    const body = await request.json().catch(() => null);
    const parsed = resendSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request." }, { status: 400 });
    }

    const existing = await prisma.emailOtp.findUnique({
      where: { id: parsed.data.challengeId },
    });
    if (!existing) {
      return NextResponse.json(
        { error: "Verification session expired. Please try again." },
        { status: 404 }
      );
    }

    const elapsedSec = Math.floor(
      (Date.now() - existing.createdAt.getTime()) / 1000
    );
    if (elapsedSec < OTP_RESEND_COOLDOWN_SECONDS) {
      const wait = OTP_RESEND_COOLDOWN_SECONDS - elapsedSec;
      return NextResponse.json(
        { error: `Please wait ${wait}s before requesting a new code.` },
        { status: 429 }
      );
    }

    const user = await prisma.user.findUnique({
      where: { id: existing.userId },
      select: { id: true, email: true, fullName: true },
    });
    if (!user) {
      return NextResponse.json({ error: "Account not found." }, { status: 404 });
    }

    await prisma.emailOtp.update({
      where: { id: existing.id },
      data: { usedAt: new Date() },
    });

    const purpose: OtpPurpose =
      existing.purpose === "VERIFY_EMAIL" ? "VERIFY_EMAIL" : "LOGIN";
    const ttlMinutes =
      purpose === "VERIFY_EMAIL"
        ? ACTIVATION_OTP_TTL_MINUTES
        : OTP_TTL_MINUTES;

    const code = generateOtpCode();
    const expiresAt = new Date(Date.now() + ttlMinutes * 60_000);

    const fresh = await prisma.emailOtp.create({
      data: {
        userId: user.id,
        email: user.email,
        codeHash: hashOtpCode(user.email, code),
        purpose,
        rememberMe: existing.rememberMe,
        expiresAt,
      },
      select: { id: true, expiresAt: true },
    });

    const delivery = await sendLoginOtpEmail({
      to: user.email,
      fullName: user.fullName,
      code,
      purpose,
    });

    return NextResponse.json({
      challengeId: fresh.id,
      purpose,
      expiresAt: fresh.expiresAt.toISOString(),
      deliveredVia: delivery.deliveredVia,
      ...(delivery.devPreviewOtp
        ? { devPreviewOtp: delivery.devPreviewOtp }
        : {}),
    });
  } catch (error) {
    console.error("[auth/otp/resend] Unexpected error:", error);
    return NextResponse.json(
      { error: "Could not resend verification code." },
      { status: 500 }
    );
  }
}
