import { NextRequest, NextResponse } from "next/server";
import { Prisma } from "@prisma/client";
import { prisma } from "@/lib/prisma";
import { hashPassword } from "@/lib/auth";
import {
  ACTIVATION_LINK_TTL_HOURS,
  generateActivationToken,
  getSafeAppOrigin,
  hashActivationToken,
  maskEmail,
  sendAccountActivationEmail,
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

    const { fullName, email, password, portal, specialty } = parsed.data;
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

    // Create user as UNVERIFIED (emailVerifiedAt: null). Never issue a session on signup.
    const user = await prisma.user.create({
      data: {
        fullName,
        email,
        passwordHash,
        // Professional approval is granted separately through credential review.
        ...(portal === "doctor"
          ? { role: "DOCTOR", specialty }
          : { role: "PATIENT", patientProfile: { create: {} } }),
        consentAt: new Date(),
        emailVerifiedAt: null,
      },
      select: {
        id: true,
        email: true,
        fullName: true,
      },
    });

    const rawToken = generateActivationToken();
    const expiresAt = new Date(
      Date.now() + ACTIVATION_LINK_TTL_HOURS * 60 * 60_000
    );

    const challenge = await prisma.emailOtp.create({
      data: {
        userId: user.id,
        email: user.email,
        codeHash: hashActivationToken(user.email, rawToken),
        purpose: "VERIFY_EMAIL",
        rememberMe: false,
        expiresAt,
      },
      select: { id: true, expiresAt: true },
    });

    const origin = getSafeAppOrigin(request.url);
    const activationUrl = `${origin}/activate?id=${encodeURIComponent(
      challenge.id
    )}&token=${encodeURIComponent(rawToken)}`;

    const delivery = await sendAccountActivationEmail({
      to: user.email,
      fullName: user.fullName,
      activationUrl,
    });

    return NextResponse.json(
      {
        activationEmailSent: true,
        maskedEmail: maskEmail(user.email),
        expiresAt: challenge.expiresAt.toISOString(),
        deliveredVia: delivery.deliveredVia,
        ...(delivery.devPreviewUrl
          ? { devPreviewUrl: delivery.devPreviewUrl }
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
