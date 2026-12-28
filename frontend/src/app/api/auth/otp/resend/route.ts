import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import {
  generateOtpCode,
  hashOtpCode,
  OTP_RESEND_COOLDOWN_SECONDS,
  OTP_TTL_MINUTES,
  sendLoginOtpEmail,
} from "@/lib/otp";
import { prisma } from "@/lib/prisma";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";

const resendSchema = z.object({
  challengeId: z.string().trim().min(1),
});

export async function POST(request: NextRequest) {
  try {
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`otp-resend:${ip}`, 10, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Too many attempts. Please wait a minute." },
        { status: 429, headers: { "Retry-After": String(rate.retryAfterSeconds) } }
      );
    }

    const body = await request.json().catch(() => null);
    const parsed = resendSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request." }, { status: 400 });
    }

    const existing = await prisma.emailOtp.findUnique({
      where: { id: parsed.data.challengeId },
    });
    if (!existing || existing.usedAt) {
      return NextResponse.json(
        { error: "Verification session expired. Please sign in again." },
        { status: 404 }
      );
    }
    if (existing.purpose !== "LOGIN") {
      return NextResponse.json(
        {
          error:
            "Account activation uses an email link. Request a new activation link instead.",
        },
        { status: 400 }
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
      select: { id: true, email: true, fullName: true, emailVerifiedAt: true },
    });
    if (!user) {
      return NextResponse.json({ error: "Account not found." }, { status: 404 });
    }
    if (!user.emailVerifiedAt) {
      return NextResponse.json(
        {
          error:
            "Please activate your account from the emailed link before requesting a sign-in code.",
        },
        { status: 403 }
      );
    }

    const emailRate = checkRateLimit(
      `otp-resend-email:${user.email}`,
      5,
      10 * 60_000
    );
    if (!emailRate.allowed) {
      return NextResponse.json(
        { error: "Too many code requests for this account. Please wait." },
        {
          status: 429,
          headers: { "Retry-After": String(emailRate.retryAfterSeconds) },
        }
      );
    }

    await prisma.emailOtp.update({
      where: { id: existing.id },
      data: { usedAt: new Date() },
    });

    const code = generateOtpCode();
    const expiresAt = new Date(Date.now() + OTP_TTL_MINUTES * 60_000);

    const fresh = await prisma.emailOtp.create({
      data: {
        userId: user.id,
        email: user.email,
        codeHash: hashOtpCode(user.email, code),
        purpose: "LOGIN",
        rememberMe: existing.rememberMe,
        expiresAt,
      },
      select: { id: true, expiresAt: true },
    });

    const delivery = await sendLoginOtpEmail({
      to: user.email,
      fullName: user.fullName,
      code,
      purpose: "LOGIN",
    });

    if (
      process.env.NODE_ENV === "production" &&
      delivery.deliveredVia !== "smtp"
    ) {
      return NextResponse.json(
        {
          error:
            "Verification email service is temporarily unavailable. Please try again shortly.",
        },
        { status: 503 }
      );
    }

    return NextResponse.json({
      challengeId: fresh.id,
      purpose: "LOGIN",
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
