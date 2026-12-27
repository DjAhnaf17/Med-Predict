import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import { guard, reply, fail } from "@/lib/care";

export async function GET() {
  const u = await getCurrentUser();
  if (!u) return fail("Sign in.", 401);
  const where = { userId: u.id };
  const [items, unread, settings, threads] = await Promise.all([
    prisma.notice.findMany({
      where,
      orderBy: { createdAt: "desc" },
      take: 40,
      select: {
        kind: true,
        readAt: true,
        createdAt: true,
        id: true,
        visitId: true,
      },
    }),
    prisma.notice.count({ where: { ...where, readAt: null } }),
    prisma.user.findUniqueOrThrow({
      where: { id: u.id },
      select: { emailAlerts: true },
    }),
    prisma.notice.groupBy({
      by: ["visitId"],
      where: { ...where, kind: "New message", readAt: null },
      _count: true,
    }),
  ]);
  return reply({
    items,
    unread,
    ...settings,
    threads: Object.fromEntries(threads.map((t) => [t.visitId, t._count])),
  });
}
export async function POST(req: Request) {
  const u = await getCurrentUser();
  if (!u) return fail("Sign in.", 401);
  const error = guard(req, u.id);
  if (error) return error;
  const parsed = z
    .union([
      z.object({ emailAlerts: z.boolean() }).strict(),
      z.object({ read: z.string().min(1) }).strict(),
    ])
    .safeParse(await req.json().catch(() => null));
  if (!parsed.success) return fail("Check your selection.");
  const data = parsed.data;
  if ("emailAlerts" in data) {
    await prisma.user.update({
      where: { id: u.id },
      data: { emailAlerts: data.emailAlerts },
    });
    if (!data.emailAlerts)
      await prisma.notice.updateMany({
        where: { userId: u.id, sentAt: null },
        data: { retryAt: null },
      });
  } else
    await prisma.notice.updateMany({
      where: {
        userId: u.id,
        readAt: null,
        ...(data.read === "all" ? {} : { id: data.read }),
      },
      data: { readAt: new Date() },
    });
  return reply({ ok: true });
}
