import { createHmac, randomUUID } from "node:crypto";
import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { atomic, guard, reply, fail } from "@/lib/care";
import { visitAccess, windowFor } from "@/lib/consult";
import { prisma } from "@/lib/prisma";
const sdp = z.string().startsWith("v=0").max(65536);
const action = z.discriminatedUnion("action", [
  z.object({ action: z.literal("start"), sdp }),
  z.object({ action: z.literal("answer"), id: z.string(), sdp }),
  z.object({ action: z.literal("end"), id: z.string() }),
]);
const visitKey = (req: Request) =>
  new URL(req.url).searchParams.get("visit") ?? "";
export async function GET(req: Request) {
  const user = await getCareActor();
  if (!user || !["PATIENT", "DOCTOR"].includes(user.role))
    return fail("Sign in.", 403);
  const doctor = user.role === "DOCTOR";
  const id = visitKey(req);
  const url = new URL(req.url);
  const heartbeat = url.searchParams.get("connected") === "1";
  const visit = await prisma.appointment.findFirst({
    where: { ...visitAccess(id, user), status: "ACCEPTED" },
    select: {
      startsAt: true,
      duration: true,
      calls: {
        where: { endedAt: null, expiresAt: { gt: new Date() } },
        take: 1,
        select: {
          id: true,
          offer: !heartbeat && !doctor,
          answer: !heartbeat && doctor,
        },
      },
    },
  });
  if (!visit) return fail("Visit unavailable.", 404);
  const { opens, expires } = windowFor(visit.startsAt, visit.duration);
  if (Date.now() < opens || Date.now() >= expires)
    return fail("Outside the video window.", 409);
  const call = visit.calls[0];
  const iceServers: RTCIceServer[] = [];
  if (url.searchParams.get("join") === "1") {
    const { TURN_URL, TURN_SECRET, STUN_URL } = process.env;
    if (STUN_URL) iceServers.push({ urls: STUN_URL });
    if (TURN_URL && TURN_SECRET) {
      const username = Math.ceil(expires / 1000) + ":" + randomUUID();
      iceServers.push({
        urls: TURN_URL,
        username,
        credential: createHmac("sha1", TURN_SECRET)
          .update(username)
          .digest("base64"),
      });
    }
  }
  return reply({
    expires,
    iceServers,
    call: call ? { id: call.id, sdp: doctor ? call.answer : call.offer } : null,
  });
}
export async function POST(req: Request) {
  const user = await getCareActor();
  if (!user || !["PATIENT", "DOCTOR"].includes(user.role))
    return fail("Sign in.", 403);
  const err = guard(req, user.id);
  if (err) return err;
  const parsed = action.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return fail("Invalid session.");
  const input = parsed.data,
    visitId = visitKey(req);
  if (
    (input.action === "start" && user.role !== "DOCTOR") ||
    (input.action === "answer" && user.role !== "PATIENT")
  )
    return fail("Action unavailable.", 403);
  return atomic(async (tx) => {
    const visit = await tx.appointment.findFirst({
      where: { ...visitAccess(visitId, user), status: "ACCEPTED" },
      select: { startsAt: true, duration: true },
    });
    if (!visit) return fail("Visit unavailable.", 404);
    const { opens, expires } = windowFor(visit.startsAt, visit.duration);
    const now = new Date();
    if (+now < opens || +now >= expires)
      return fail("Outside the video window.", 409);
    const end = { endedAt: now, offer: null, answer: null };
    if (input.action === "start") {
      await tx.videoVisit.updateMany({
        where: { visitId, endedAt: null },
        data: end,
      });
      return reply(
        await tx.videoVisit.create({
          data: { visitId, offer: input.sdp, expiresAt: new Date(expires) },
          select: { id: true },
        }),
      );
    }
    const result = await tx.videoVisit.updateMany({
      where: {
        id: input.id,
        visitId,
        endedAt: null,
        expiresAt: { gt: now },
        ...(input.action === "answer" ? { answer: null } : {}),
      },
      data: input.action === "end" ? end : { answer: input.sdp, offer: null },
    });
    return result.count
      ? reply({ ok: true })
      : fail("Room changed. Rejoin the visit.", 409);
  });
}
