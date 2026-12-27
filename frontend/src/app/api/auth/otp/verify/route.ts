import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { createSessionAndSetCookie } from "@/lib/auth";
import { hashOtpCode, OTP_MAX_ATTEMPTS, safeEqualHex } from "@/lib/otp";
import { prisma } from "@/lib/prisma";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";

const verifySchema = z.object({
  challengeId: z.string().trim().min(1),
  code: z
    .string()
    .trim()
    .regex(/^\d{6}$/, "Enter the 6-digit verification code."),
});

export async function POST(request: NextRequest) {
  try {
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`otp-verify:${ip}`, 15, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Too many attempts. Please wait a minute and try again." },
        {
          status: 429,
          headers: { "Retry-After": String(rate.retryAfterSeconds) },
        }
      );
    }

    const body = await request.json().catch(() => null);
    const parsed = verifySchema.safeParse(body);
    if (!parsed.success) {
      return NextResponse.json(
        { error: parsed.error.issues[0]?.message ?? "Invalid code format." },
        { status: 400 }
      );
    }

    const { challengeId, code } = parsed.data;
    const challenge = await prisma.emailOtp.findUnique({
      where: { id: challengeId },
    });

    if (!challenge || challenge.usedAt) {
      return NextResponse.json(
        { error: "This code is no longer valid. Please sign in again." },
        { status: 400 }
      );
    }

    if (challenge.expiresAt < new Date()) {
      await prisma.emailOtp.update({
        where: { id: challenge.id },
        data: { usedAt: new Date() },
      });
      return NextResponse.json(
        { error: "This code has expired. Request a new code." },
        { status: 400 }
      );
    }

    if (challenge.attempts >= OTP_MAX_ATTEMPTS) {
      await prisma.emailOtp.update({
        where: { id: challenge.id },
        data: { usedAt: new Date() },
      });
      return NextResponse.json(
        { error: "Too many wrong attempts. Please request a new code." },
        { status: 429 }
      );
    }

    const expected = hashOtpCode(challenge.email, code);
    if (!safeEqualHex(challenge.codeHash, expected)) {
      const updated = await prisma.emailOtp.update({
        where: { id: challenge.id },
        data: { attempts: { increment: 1 } },
        select: { attempts: true },
      });
      const remaining = Math.max(0, OTP_MAX_ATTEMPTS - updated.attempts);
      return NextResponse.json(
        {
          error:
            remaining > 0
              ? `Incorrect code. ${remaining} attempt${remaining === 1 ? "" : "s"} left.`
              : "Too many wrong attempts. Please request a new code.",
        },
        { status: 401 }
      );
    }

    // Consume OTP (single-use)
    const consumed = await prisma.emailOtp.updateMany({
      where: { id: challenge.id, usedAt: null, expiresAt: {gt: new Date()}, attempts: {lt: OTP_MAX_ATTEMPTS} },
      data: { usedAt: new Date() },
    });
    if (!consumed.count) return NextResponse.json({error:"Request a new code."}, {status:401});

    const user = await prisma.user.findUnique({
      where: { id: challenge.userId },
      select: { id: true, email: true, fullName: true, role: true },
    });

    if (!user) {
      return NextResponse.json({ error: "Account not found." }, { status: 404 });
    }

    const response = NextResponse.json({ user }, { status: 200 });
    await createSessionAndSetCookie({
      userId: user.id,
      role: user.role,
      rememberMe: challenge.rememberMe,
      request,
      response,
    });

    return response;
  } catch (error) {
    console.error("[auth/otp/verify] Unexpected error:", error);
    return NextResponse.json(
      { error: "Could not verify code. Please try again." },
      { status: 500 }
    );
  }
}
