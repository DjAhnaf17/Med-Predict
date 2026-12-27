import { NextRequest, NextResponse } from "next/server";
import { Prisma } from "@prisma/client";
import { prisma } from "@/lib/prisma";
import { hashPassword } from "@/lib/auth";
import {
  ACTIVATION_OTP_TTL_MINUTES,
  generateOtpCode,
  hashOtpCode,
  maskEmail,
  sendLoginOtpEmail,
} from "@/lib/otp";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";
import { registerSchema } from "@/lib/validation";

export async function POST(request: NextRequest) {
  try {
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`register:${ip}`, 10, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Too many attempts. Please wait a moment and try again." },
        {
          status: 429,
          headers: { "Retry-After": String(rate.retryAfterSeconds) },
        }
      );
    }

    const body = await request.json().catch(() => null);
    if (!body || typeof body !== "object") {
      return NextResponse.json(
        { error: "Invalid request payload." },
        { status: 400 }
      );
    }

    const parsed = registerSchema.safeParse(body);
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

    const { fullName, email, password } = parsed.data;
    const passwordHash = await hashPassword(password);

    const existing = await prisma.user.findUnique({
      where: { email },
      select: { id: true },
    });

    if (existing) {
      return NextResponse.json(
        {
          error:
            "Unable to create an account with that email. Try signing in instead.",
          fieldErrors: {
            email: "An account with this email may already exist.",
          },
        },
        { status: 409 }
      );
    }

    // Create user as UNVERIFIED (emailVerifiedAt: null). Do NOT issue a session cookie yet.
    const user = await prisma.user.create({
      data: {
        fullName,
        email,
        passwordHash,
        role: "PATIENT",
        consentAt: new Date(),
        emailVerifiedAt: null,
        patientProfile: {
          create: {},
        },
      },
      select: {
        id: true,
        email: true,
        fullName: true,
      },
    });

    const code = generateOtpCode();
    const expiresAt = new Date(
      Date.now() + ACTIVATION_OTP_TTL_MINUTES * 60_000
    );

    const challenge = await prisma.emailOtp.create({
      data: {
        userId: user.id,
        email: user.email,
        codeHash: hashOtpCode(user.email, code),
        purpose: "VERIFY_EMAIL",
        rememberMe: false,
        expiresAt,
      },
      select: { id: true, expiresAt: true },
    });

    const delivery = await sendLoginOtpEmail({
      to: user.email,
      fullName: user.fullName,
      code,
      purpose: "VERIFY_EMAIL",
    });

    return NextResponse.json(
      {
        activationRequired: true,
        purpose: "VERIFY_EMAIL",
        challengeId: challenge.id,
        maskedEmail: maskEmail(user.email),
        expiresAt: challenge.expiresAt.toISOString(),
        deliveredVia: delivery.deliveredVia,
        ...(delivery.devPreviewOtp
          ? { devPreviewOtp: delivery.devPreviewOtp }
          : {}),
      },
      { status: 201 }
    );
  } catch (error) {
    if (
      error instanceof Prisma.PrismaClientKnownRequestError &&
      error.code === "P2002"
    ) {
      return NextResponse.json(
        {
          error:
            "Unable to create an account with that email. Try signing in instead.",
          fieldErrors: {
            email: "An account with this email may already exist.",
          },
        },
        { status: 409 }
      );
    }

    console.error("[auth/register] Unexpected error:", error);
    return NextResponse.json(
      { error: "Something went wrong while creating your account." },
      { status: 500 }
    );
  }
}
