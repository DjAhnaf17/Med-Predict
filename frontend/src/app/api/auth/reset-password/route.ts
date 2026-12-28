import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { hashPassword } from "@/lib/auth";
import { hashPasswordResetToken, safeEqualHex } from "@/lib/otp";
import { prisma } from "@/lib/prisma";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";

const resetSchema = z
  .object({
    id: z.string().trim().min(8).max(100),
    token: z.string().trim().min(20).max(200),
    password: z
      .string()
      .min(8, "Password must be at least 8 characters.")
      .max(128, "Password is too long.")
      .regex(/[A-Z]/, "Include at least one uppercase letter.")
      .regex(/[0-9]/, "Include at least one number.")
      .regex(/[^A-Za-z0-9]/, "Include at least one symbol."),
    confirmPassword: z.string().min(1, "Please confirm your password."),
  })
  .refine((data) => data.password === data.confirmPassword, {
    message: "Passwords do not match.",
    path: ["confirmPassword"],
  });

export async function POST(request: NextRequest) {
  try {
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`reset:${ip}`, 10, 60_000);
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
    const parsed = resetSchema.safeParse(body);
    if (!parsed.success) {
      const fieldErrors: Record<string, string> = {};
      for (const issue of parsed.error.issues) {
        const key = String(issue.path[0] ?? "form");
        if (!fieldErrors[key]) fieldErrors[key] = issue.message;
      }
      return NextResponse.json(
        {
          error:
            parsed.error.issues[0]?.message ?? "Please check your inputs.",
          fieldErrors,
        },
        { status: 400 }
      );
    }

    const { id, token, password } = parsed.data;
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

    if (!record || record.purpose !== "PASSWORD_RESET" || record.usedAt) {
      return NextResponse.json(
        { error: "This reset link is invalid or has already been used." },
        { status: 400 }
      );
    }

    if (record.expiresAt.getTime() < Date.now()) {
      await prisma.emailOtp.update({
        where: { id: record.id },
        data: { usedAt: new Date() },
      });
      return NextResponse.json(
        { error: "This reset link has expired. Request a new one below." },
        { status: 410 }
      );
    }

    const expectedHash = hashPasswordResetToken(record.email, token);
    if (!safeEqualHex(record.codeHash, expectedHash)) {
      return NextResponse.json(
        { error: "This reset link is invalid. Request a new one below." },
        { status: 400 }
      );
    }

    const passwordHash = await hashPassword(password);
    const now = new Date();

    const [updatedUser] = await prisma.$transaction([
      prisma.user.update({
        where: { id: record.userId },
        data: { passwordHash },
        select: { role: true },
      }),
      // Consume this reset link and invalidate any pending LOGIN/RESET tokens
      prisma.emailOtp.updateMany({
        where: {
          userId: record.userId,
          purpose: { in: ["PASSWORD_RESET", "LOGIN"] },
          usedAt: null,
        },
        data: { usedAt: now },
      }),
      // Force sign-out of all existing sessions after password change
      prisma.session.deleteMany({
        where: { userId: record.userId },
      }),
      prisma.adminAuditLog.create({
        data: {
          actorId: record.userId,
          actorEmail: record.email,
          action: "USER_PASSWORD_RESET",
          targetType: "USER",
          targetId: record.userId,
          summary: "Password reset via single-use email link; active sessions cleared",
        },
      }),
    ]);

    return NextResponse.json({
      reset: true,
      doctor: updatedUser.role === "DOCTOR",
      message: "Password updated. Sign in with your new password.",
    });
  } catch (error) {
    console.error("[auth/reset-password] Unexpected error:", error);
    return NextResponse.json(
      { error: "Unable to reset password right now. Please try again." },
      { status: 500 }
    );
  }
}
