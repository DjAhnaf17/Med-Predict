import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { atomic, guard, reply, fail, notify, verified } from "@/lib/care";

const input = z.discriminatedUnion("action", [
  z.object({
    action: z.literal("read"),
    before: z.string().max(80).optional(),
  }),
  z.object({ action: z.literal("typing") }),
  z.object({
    action: z.literal("send"),
    text: z.string().trim().min(1).max(2000),
    clientId: z.uuid(),
  }),
]);
export async function POST(req: Request) {
  const user = await getCurrentUser();
  if (!user || !["PATIENT", "DOCTOR"].includes(user.role))
    return fail("Sign in.", 403);
  const error = guard(req, user.id);
  if (error) return error;
  const visitId = new URL(req.url).searchParams.get("visit");
  const parsed = input.safeParse(await req.json().catch(() => null));
  if (!visitId || !parsed.success)
    return fail("Check the conversation and message.");
  const data = parsed.data,
    doctor = user.role === "DOCTOR",
    senderId = user.id;
  return atomic(async (tx) => {
    const visit = await tx.appointment.findFirst({
      where: {
        id: visitId,
        doctor: verified,
        patient: { role: "PATIENT" },
        ...(doctor ? { doctorId: senderId } : { patientId: senderId }),
        status: { in: ["ACCEPTED", "COMPLETED"] },
      },
    });
    if (!visit) return fail("Conversation unavailable.", 404);
    const open = visit.status === "ACCEPTED",
      recipient = doctor ? visit.patientId : visit.doctorId;
    const typing = doctor ? visit.patientTyping : visit.doctorTyping;
    if (data.action === "read") {
      const where = { visitId, senderId: recipient, readAt: null };
      const cursor = data.before
        ? await tx.visitMessage.findFirst({
            where: { visitId, id: data.before },
          })
        : null;
      if (data.before && !cursor) return fail("Unknown message.", 404);
      const page = await tx.visitMessage.findMany({
        where: { visitId },
        orderBy: [{ createdAt: "desc" }, { id: "desc" }],
        take: 51,
        ...(cursor ? { cursor: { id: cursor.id }, skip: 1 } : {}),
      });
      const messages = page.slice(0, 50).reverse();
      const unread = messages.filter(
        (m) => m.senderId === recipient && !m.readAt,
      );
      if (unread.length) {
        await tx.visitMessage.updateMany({
          where: { ...where, id: { in: unread.map((m) => m.id) } },
          data: { readAt: new Date() },
        });
        await tx.notice.updateMany({
          where: {
            userId: senderId,
            visitId,
            readAt: null,
            kind: "New message",
            dedupe: {
              in: unread.map((m) => [senderId, "New message", m.id].join(":")),
            },
          },
          data: { readAt: new Date() },
        });
      }
      return reply({
        open,
        more: page.length > 50,
        typing: !!(open && typing && Date.now() - +typing < 4500),
        messages: messages.map((m) => ({
          id: m.id,
          mine: m.senderId === senderId,
          text: m.text,
          createdAt: m.createdAt,
          read: !!m.readAt,
        })),
      });
    }
    if (!open) return fail("Thread closed.", 409);
    if (data.action === "typing") {
      await tx.appointment.update({
        where: { id: visitId },
        data: doctor
          ? { doctorTyping: new Date() }
          : { patientTyping: new Date() },
      });
      return reply({ ok: true });
    }
    const prior = await tx.visitMessage.findUnique({
      where: { senderId_clientId: { senderId, clientId: data.clientId } },
    });
    if (prior)
      return prior.visitId === visitId && prior.text === data.text
        ? reply({ ok: true })
        : fail("Message conflict.", 409);
    const msg = await tx.visitMessage.create({
      data: { senderId, visitId, text: data.text, clientId: data.clientId },
    });
    await notify(tx, recipient, "New message", msg.id, visitId);
    return reply({ ok: true }, 201);
  });
}
