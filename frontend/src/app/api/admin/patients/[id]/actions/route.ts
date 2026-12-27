import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import {
  ACTIVATION_OTP_TTL_MINUTES,
  generateOtpCode,
  hashOtpCode,
  sendLoginOtpEmail,
} from "@/lib/otp";
import { prisma } from "@/lib/prisma";

const actionSchema = z.discriminatedUnion("action", [
  z.object({ action: z.literal("force_logout") }),
  z.object({ action: z.literal("resend_activation") }),
  z.object({
    action: z.literal("verify_email"),
    reason: z.string().trim().min(3).max(200).optional(),
  }),
  z.object({
    action: z.literal("toggle_suspend"),
    suspend: z.boolean(),
    reason: z.string().trim().min(3).max(240),
  }),
]);

export async function POST(
  req: Request,
  context: { params: Promise<{ id: string }> },
) {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);
  const err = guard(req, actor.id);
  if (err) return err;

  const { id } = await context.params;
  if (!id || id.length > 100) return fail("Invalid user ID.", 400);

  const parsed = actionSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Check action parameters and try again.");
  }

  const target = await prisma.user.findUnique({
    where: { id },
    select: { id: true, email: true, fullName: true, emailVerifiedAt: true, role: true },
  });
  if (!target) return fail("User not found.", 404);

  const input = parsed.data;

  if (input.action === "force_logout") {
    const deleted = await prisma.session.deleteMany({ where: { userId: target.id } });
    await prisma.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: "USER_FORCE_LOGOUT",
        targetType: "USER",
        targetId: target.id,
        summary: `Revoked ${deleted.count} active session(s) for ${target.email}`,
      },
    });
    return reply({ ok: true, message: `Signed out ${deleted.count} active session(s).` });
  }

  if (input.action === "verify_email") {
    if (target.emailVerifiedAt) {
      return reply({ ok: true, message: "Email is already verified." });
    }
    await prisma.user.update({
      where: { id: target.id },
      data: { emailVerifiedAt: new Date() },
    });
    await prisma.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: "USER_EMAIL_VERIFIED_BY_ADMIN",
        targetType: "USER",
        targetId: target.id,
        summary: input.reason || `Manually verified ${target.email}`,
      },
    });
    return reply({ ok: true, message: "Email marked as verified." });
  }

  if (input.action === "resend_activation") {
    if (target.emailVerifiedAt) {
      return fail("Account email is already verified.", 409);
    }
    const code = generateOtpCode();
    const expiresAt = new Date(Date.now() + ACTIVATION_OTP_TTL_MINUTES * 60_000);
    await prisma.emailOtp.create({
      data: {
        userId: target.id,
        email: target.email.toLowerCase(),
        codeHash: hashOtpCode(target.email, code),
        purpose: "VERIFY_EMAIL",
        expiresAt,
      },
    });
    const delivered = await sendLoginOtpEmail({
      to: target.email,
      fullName: target.fullName,
      code,
      purpose: "VERIFY_EMAIL",
    });
    await prisma.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: "USER_ACTIVATION_RESENT",
        targetType: "USER",
        targetId: target.id,
        summary: `Resent activation OTP via ${delivered.deliveredVia} to ${target.email}`,
      },
    });
    return reply({
      ok: true,
      message:
        delivered.deliveredVia === "smtp"
          ? `Activation OTP sent to ${target.email}.`
          : "Activation OTP generated (SMTP not configured; logged server-side).",
    });
  }

  if (input.action === "toggle_suspend") {
    if (target.id === actor.id && input.suspend) {
      return fail("You cannot suspend your own admin account.", 400);
    }
    if (input.suspend) {
      await prisma.session.deleteMany({ where: { userId: target.id } });
    }
    await prisma.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: input.suspend ? "USER_SUSPENDED" : "USER_RESTORED",
        targetType: "USER",
        targetId: target.id,
        summary: input.reason,
      },
    });
    return reply({
      ok: true,
      suspended: input.suspend,
      message: input.suspend
        ? "Account marked suspended and active sessions cleared."
        : "Account restored.",
    });
  }

  return fail("Unsupported action.", 400);
}
