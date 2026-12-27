import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import { atomic, canPractice, fail, guard, reply } from "@/lib/care";
const edit = z.union([
  z.object({ remove: z.string().min(1) }).strict(),
  z
    .object({
      times: z.array(z.iso.datetime()).min(1).max(96),
      duration: z.union([
        z.literal(15),
        z.literal(30),
        z.literal(45),
        z.literal(60),
      ]),
    })
    .strict(),
]);
export async function GET(req: Request) {
  const u = await getCurrentUser();
  if (!u || !["PATIENT", "DOCTOR"].includes(u.role))
    return fail("Sign in.", 403);
  const doctorId =
    u.role === "DOCTOR" ? u.id : new URL(req.url).searchParams.get("doctorId");
  if (!doctorId || !(await canPractice(doctorId)))
    return fail("Verified doctor required.", 403);
  const slots = await prisma.doctorSlot.findMany({
    where: { doctorId, startsAt: { gt: new Date() } },
    orderBy: { startsAt: "asc" },
    select: { id: true, startsAt: true, duration: true },
  });
  const booked = await prisma.appointment.findMany({
    where: {
      doctorId,
      startsAt: { gt: new Date() },
      status: { in: ["ACCEPTED", "COMPLETED"] },
    },
    select: { startsAt: true },
  });
  const reserved = new Set(booked.map((b) => b.startsAt.getTime()));
  return reply(slots.filter((s) => !reserved.has(s.startsAt.getTime())));
}
export async function POST(req: Request) {
  const u = await getCurrentUser();
  if (u?.role !== "DOCTOR") return fail("Doctor sign-in required.", 403);
  const error = guard(req, u.id);
  if (error) return error;
  const parsed = edit.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return fail("Choose a valid schedule.");
  const input = parsed.data,
    doctorId = u.id;
  return atomic(async (tx) => {
    if (!(await canPractice(doctorId, tx)))
      return fail("Verification required.", 403);
    if ("remove" in input) {
      const slot = await tx.doctorSlot.findFirst({
        where: { doctorId, id: input.remove },
      });
      if (!slot) return fail("Unknown slot.", 404);
      if (
        await tx.appointment.count({
          where: {
            doctorId,
            startsAt: slot.startsAt,
            status: { in: ["PENDING", "ACCEPTED", "COMPLETED"] },
          },
        })
      )
        return fail(
          "Resolve existing appointments before removing a slot.",
          409,
        );
      await tx.doctorSlot.delete({ where: { id: slot.id } });
    } else {
      const times = input.times.map((t) => new Date(t));
      if (
        times.some(
          (t) =>
            +t <= Date.now() || +t > Date.now() + 366 * 86400000 || +t % 900000,
        )
      )
        return fail("Choose future quarter-hour times within one year.");
      const slots = await tx.doctorSlot.findMany({
        where: { doctorId, startsAt: { gt: new Date(Date.now() - 3600000) } },
        select: { startsAt: true, duration: true },
      });
      times.sort((a, b) => +a - +b);
      if (
        times.some(
          (t, i) => i > 0 && +t - +times[i - 1] < input.duration * 60000,
        )
      )
        return fail("Selected slots overlap.", 409);
      const booked = await tx.appointment.findMany({
        where: {
          doctorId,
          status: { in: ["ACCEPTED", "COMPLETED"] },
          startsAt: { gt: new Date(Date.now() - 3600000) },
        },
        select: { startsAt: true, duration: true },
      });
      if (
        times.some((t) =>
          [...booked, ...slots].some(
            (b) =>
              +t < +b.startsAt + b.duration * 60000 &&
              +t + input.duration * 60000 > +b.startsAt,
          ),
        )
      )
        return fail(
          "A published slot or appointment overlaps this schedule.",
          409,
        );
      await tx.doctorSlot.createMany({
        data: times.map((startsAt) => ({
          doctorId,
          startsAt,
          duration: input.duration,
        })),
      });
    }
    return reply({ ok: true });
  });
}
