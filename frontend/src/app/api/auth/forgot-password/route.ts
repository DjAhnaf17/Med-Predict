import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { prisma } from "@/lib/prisma";
import {
  generateActivationToken,
  getSafeAppOrigin,
  hashPasswordResetToken,
  PASSWORD_RESET_TTL_MINUTES,
  sendPasswordResetEmail,
} from "@/lib/otp";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";

const forgotSchema = z.object({
  email: z
    .string()
    .trim()
    .toLowerCase()
    .email("Enter a valid email address.")
    .max(180),
});

const GENERIC_OK =
  "If an account exists for that email, we’ve sent a password reset link.";

export async function POST(request: NextRequest) {
  try {
    const body = await request.json().catch(() => null);
    const parsed = forgotSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json(
        { error: parsed.error.issues[0]?.message ?? "Enter a valid email address." },
        { status: 400 }
      );
    }

    const { email } = parsed.data;
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`forgot:${ip}:${email}`, 5, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Too many requests. Please wait a minute before trying again." },
        {
          status: 429,
          headers: { "Retry-After": String(rate.retryAfterSeconds) },
        }
      );
    }

    // Never reveal whether an email exists (prevents account enumeration).
    const user = await prisma.user.findUnique({
      where: { email },
      select: { id: true, email: true, fullName: true },
    });

    if (!user) {
      return NextResponse.json({ message: GENERIC_OK });
    }

    await prisma.emailOtp.updateMany({
      where: {
        userId: user.id,
        purpose: "PASSWORD_RESET",
        usedAt: null,
      },
      data: { usedAt: new Date() },
    });

    const rawToken = generateActivationToken();
    const expiresAt = new Date(
      Date.now() + PASSWORD_RESET_TTL_MINUTES * 60_000
    );

    const record = await prisma.emailOtp.create({
      data: {
        userId: user.id,
        email: user.email,
        codeHash: hashPasswordResetToken(user.email, rawToken),
        purpose: "PASSWORD_RESET",
        rememberMe: false,
        expiresAt,
      },
      select: { id: true },
    });

    const origin = getSafeAppOrigin(request.url);
    const resetUrl = `${origin}/reset-password?id=${encodeURIComponent(
      record.id
    )}&token=${encodeURIComponent(rawToken)}`;

    const delivery = await sendPasswordResetEmail({
      to: user.email,
      fullName: user.fullName,
      resetUrl,
    });

    return NextResponse.json({
      message: GENERIC_OK,
      ...(delivery.devPreviewUrl
        ? { devPreviewUrl: delivery.devPreviewUrl }
        : {}),
    });
  } catch (error) {
    console.error("[auth/forgot-password] Unexpected error:", error);
    return NextResponse.json(
      { error: "Unable to send the reset email right now." },
      { status: 500 }
    );
  }
}
