import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { verifyPassword } from "@/lib/auth";
import {
  generateOtpCode,
  hashOtpCode,
  maskEmail,
  OTP_TTL_MINUTES,
  sendLoginOtpEmail,
  type OtpPurpose,
} from "@/lib/otp";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";
import { loginSchema } from "@/lib/validation";

const DUMMY_HASH =
  "$2b$12$C6UzMDM.H6dfI/f/IKcEe.lY9E9cX1sL2xQ5h6k8j9mN0pQ1rS2tU";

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

    const { email, password } = parsed.data;
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`login:${ip}:${email}`, 10, 60_000);
    const accountRate = checkRateLimit(`login-email:${email}`, 15, 15 * 60_000);
    if (!rate.allowed || !accountRate.allowed) {
      const retryAfter = !rate.allowed
        ? rate.retryAfterSeconds
        : accountRate.retryAfterSeconds;
      return NextResponse.json(
        { error: "Too many sign-in attempts. Please wait and try again." },
        {
          status: 429,
          headers: { "Retry-After": String(retryAfter) },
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
        emailVerifiedAt: true,
      },
    });

    const isValid = await verifyPassword(
      password,
      user?.passwordHash ?? DUMMY_HASH
    );

    if (!user || !isValid) {
      return NextResponse.json(
        { error: "Invalid email or password." },
        { status: 401 }
      );
    }

    // Existing API clients may omit the portal. Never use the selector as a role grant.
    if (parsed.data.doctor !== undefined && parsed.data.doctor !== (user.role === "DOCTOR")) {
      return NextResponse.json(
        { error: user.role === "DOCTOR" ? "Select Doctor to sign in with this account." : "Select Patient to sign in with this account." },
        { status: 403 }
      );
    }

    // Block sign-in until the user activates their account via the emailed link.
    if (!user.emailVerifiedAt) {
      return NextResponse.json(
        {
          error:
            "Please activate your account from the email we sent you before signing in.",
          activationRequired: true,
        },
        { status: 403 }
      );
    }

    const purpose: OtpPurpose = "LOGIN";
    const ttlMinutes = OTP_TTL_MINUTES;

    await prisma.emailOtp.updateMany({
      where: { userId: user.id, purpose: "LOGIN", usedAt: null },
      data: { usedAt: new Date() },
    });

    const code = generateOtpCode();
    const expiresAt = new Date(Date.now() + ttlMinutes * 60_000);

    const challenge = await prisma.emailOtp.create({
      data: {
        userId: user.id,
        email: user.email,
        codeHash: hashOtpCode(user.email, code),
        purpose,
        rememberMe: false,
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

    return NextResponse.json(
      {
        otpRequired: true,
        purpose,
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
