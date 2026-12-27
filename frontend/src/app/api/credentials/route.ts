import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import { atomic, fail, guard, notify, reply } from "@/lib/care";

const field = z.string().trim().min(2).max(120);
const submission = z
  .object({ registration: field, authority: field, evidence: field })
  .strict();
const decision = z
  .object({
    userId: field,
    version: z.iso.datetime(),
    status: z.enum(["VERIFIED", "REJECTED", "REVOKED"]),
  })
  .strict();
export async function GET() {
  const user = await getCurrentUser();
  if (user?.role === "ADMIN")
    return reply(
      await prisma.doctorCredential.findMany({
        where: { user: { role: "DOCTOR" } },
        include: { user: { select: { fullName: true, specialty: true } } },
        orderBy: { updatedAt: "desc" },
      }),
    );
  if (user?.role !== "DOCTOR") return fail("Doctor sign-in required.", 403);
  return reply(
    await prisma.doctorCredential.findUnique({ where: { userId: user.id } }),
  );
}
export async function POST(req: Request) {
  const user = await getCurrentUser();
  if (!user) return fail("Sign in.", 401);
  const error = guard(req, user.id);
  if (error) return error;
  const body = await req.json().catch(() => null);
  if (user.role === "DOCTOR") {
    const parsed = submission.safeParse(body);
    if (!parsed.success)
      return fail(
        "Enter the registration, licensing authority and document reference.",
      );
    const userId = user.id;
    return atomic(async (tx) => {
      const old = await tx.doctorCredential.findUnique({ where: { userId } });
      if (old?.status === "VERIFIED" || old?.status === "PENDING")
        return fail("Already submitted.", 409);
      const data = {
        ...parsed.data,
        registration: parsed.data.registration.toUpperCase(),
        authority: parsed.data.authority.toUpperCase(),
        status: "PENDING",
        reviewedBy: null,
      };
      await tx.doctorCredential.upsert({
        where: { userId },
        create: { userId, ...data },
        update: data,
      });
      return reply({ ok: true });
    });
  }
  if (user.role !== "ADMIN") return fail("Administrator required.", 403);
  const parsed = decision.safeParse(body);
  if (!parsed.success)
    return fail("Choose an application and review decision.");
  const { userId, status, version } = parsed.data;
  return atomic(async (tx) => {
    const updated = await tx.doctorCredential.updateMany({
      where: {
        userId,
        updatedAt: new Date(version),
        user: { role: "DOCTOR" },
        status: status === "REVOKED" ? "VERIFIED" : "PENDING",
      },
      data: { status, reviewedBy: user.id },
    });
    if (!updated.count) return fail("Review changed. Refresh first.", 409);
    await tx.adminAuditLog.create({
      data: {
        actorId: user.id,
        actorEmail: user.email,
        action: "DOCTOR_" + status,
        targetType: "DOCTOR",
        targetId: userId,
        summary: "Credential review " + status.toLowerCase(),
      },
    });
    await notify(tx, userId, "Credential review updated", version);
    return reply({ ok: true });
  });
}
