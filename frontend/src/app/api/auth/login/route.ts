import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { verifyPassword } from "@/lib/auth";
import {
  generateOtpCode,
  hashOtpCode,
  OTP_TTL_MINUTES,
  sendLoginOtpEmail,
} from "@/lib/otp";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";
import { loginSchema } from "@/lib/validation";

const DUMMY_HASH =
  "$2b$12$C6UzMDM.H6dfI/f/IKcEe.lY9E9cX1sL2xQ5h6k8j9mN0pQ1rS2tU";

function maskEmail(email: string): string {
  const [local, domain] = email.split("@");
  if (!local || !domain) return email;
  if (local.length <= 2) return `${local[0] ?? "*"}***@${domain}`;
  return `${local.slice(0, 2)}${"*".repeat(Math.min(4, local.length - 2))}@${domain}`;
}

export async function POST(request: NextRequest) {
  try {
    const body = await request.json().catch(() => null);
    if (!body || typeof body !== "object") {
      return NextResponse.json(
        { error: "Invalid request payload." },
        { status: 400 }
      );
    }

    const parsed = loginSchema.safeParse(body);
    if (!parsed.success) {
      const fieldErrors: Record<string, string> = {};
      for (const issue of parsed.error.issues) {
        const key = String(issue.path[0] ?? "form");
        if (!fieldErrors[key]) fieldErrors[key] = issue.message;
      }
      return NextResponse.json(
        {
          error: parsed.error.issues[0]?.message ?? "Please check your inputs.",
          fieldErrors,
        },
        { status: 400 }
      );
    }

    const { email, password, rememberMe } = parsed.data;
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`login:${ip}:${email}`, 10, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Too many sign-in attempts. Please wait and try again." },
        {
          status: 429,
          headers: { "Retry-After": String(rate.retryAfterSeconds) },
        }
      );
    }

    const user = await prisma.user.findUnique({
      where: { email },
      select: {
        id: true,
        email: true,
        fullName: true,
        role: true,
        passwordHash: true,
      },
    });

    const isValid = await verifyPassword(
      password,
      user?.passwordHash ?? DUMMY_HASH
    );

    if (!user || !isValid || (body.doctor === true && user.role !== "DOCTOR")) {
      return NextResponse.json(
        { error: "Invalid email or password." },
        { status: 401 }
      );
    }

    // Invalidate any previous unused OTPs for this user
    await prisma.emailOtp.updateMany({
      where: { userId: user.id, usedAt: null },
      data: { usedAt: new Date() },
    });

    const code = generateOtpCode();
    const expiresAt = new Date(Date.now() + OTP_TTL_MINUTES * 60_000);

    const challenge = await prisma.emailOtp.create({
      data: {
        userId: user.id,
        email: user.email,
        codeHash: hashOtpCode(user.email, code),
        rememberMe,
        expiresAt,
      },
      select: { id: true, expiresAt: true },
    });

    const delivery = await sendLoginOtpEmail({
      to: user.email,
      fullName: user.fullName,
      code,
    });

    return NextResponse.json(
      {
        otpRequired: true,
        challengeId: challenge.id,
        maskedEmail: maskEmail(user.email),
        expiresAt: challenge.expiresAt.toISOString(),
        deliveredVia: delivery.deliveredVia,
        ...(delivery.devPreviewOtp
          ? { devPreviewOtp: delivery.devPreviewOtp }
          : {}),
      },
      { status: 200 }
    );
  } catch (error) {
    console.error("[auth/login] Unexpected error:", error);
    return NextResponse.json(
      { error: "Something went wrong while signing you in." },
      { status: 500 }
    );
  }
}
