import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { prisma } from "@/lib/prisma";
import {
  ACTIVATION_LINK_TTL_HOURS,
  generateActivationToken,
  getSafeAppOrigin,
  hashActivationToken,
  sendAccountActivationEmail,
} from "@/lib/otp";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";

const resendSchema = z.object({
  email: z.string().trim().toLowerCase().email("Enter a valid email address.").max(180),
});

const GENERIC_OK =
  "If an unverified account exists for that email, we’ve sent a new activation link.";

export async function POST(request: NextRequest) {
  try {
    const body = await request.json().catch(() => null);
    const parsed = resendSchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json(
        { error: parsed.error.issues[0]?.message ?? "Enter a valid email address." },
        { status: 400 }
      );
    }

    const { email } = parsed.data;
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`activate-resend:${ip}:${email}`, 5, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Please wait a moment before requesting another email." },
        {
          status: 429,
          headers: { "Retry-After": String(rate.retryAfterSeconds) },
        }
      );
    }

    // Never reveal whether the email exists or is already verified (prevents user enumeration).
    const user = await prisma.user.findUnique({
      where: { email },
      select: { id: true, email: true, fullName: true, emailVerifiedAt: true },
    });

    if (!user || user.emailVerifiedAt) {
      return NextResponse.json({ message: GENERIC_OK });
    }

    await prisma.emailOtp.updateMany({
      where: { userId: user.id, purpose: "VERIFY_EMAIL", usedAt: null },
      data: { usedAt: new Date() },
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
      select: { id: true },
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

    return NextResponse.json({
      message: GENERIC_OK,
      ...(delivery.devPreviewUrl
        ? { devPreviewUrl: delivery.devPreviewUrl }
        : {}),
    });
  } catch (error) {
    console.error("[auth/activation/resend] Unexpected error:", error);
    return NextResponse.json(
      { error: "Unable to send the activation email right now." },
      { status: 500 }
    );
  }
}
