import { Prisma } from "@prisma/client";
import { prisma } from "./prisma";
import { checkRateLimit } from "./rate-limit";

export const reply = (data: unknown, status = 200) =>
  Response.json(data, {
    status,
    headers: { "Cache-Control": "private, no-store" },
  });
export const fail = (error: string, status = 400) => reply({ error }, status);
export const verified = {
  role: "DOCTOR",
  credential: { is: { status: "VERIFIED" } },
};
export const canPractice = async (
  id: string,
  tx: Prisma.TransactionClient = prisma,
) =>
  !!(await tx.user.findFirst({
    where: { id, ...verified },
    select: { id: true },
  }));
export function guard(request: Request, id: string) {
  if (request.headers.get("content-type")?.split(";")[0] !== "application/json")
    return fail("Expected JSON.", 415);
  if (!checkRateLimit("care:" + id, 120, 60000).allowed)
    return fail("Please wait before trying again.", 429);
}
export async function notify(
  tx: Prisma.TransactionClient,
  userId: string,
  kind: string,
  key: string,
  visitId?: string,
) {
  const user = await tx.user.findUniqueOrThrow({
    where: { id: userId },
    select: { emailAlerts: true },
  });
  const dedupe = [userId, kind, key].join(":");
  await tx.notice.upsert({
    where: { dedupe },
    create: {
      userId,
      kind,
      dedupe,
      visitId,
      retryAt: user.emailAlerts ? new Date() : null,
    },
    update: {},
  });
}
export function atomic(
  work: (tx: Prisma.TransactionClient) => Promise<Response>,
) {
  return prisma
    .$transaction(work, { isolationLevel: "Serializable" })
    .catch((e: unknown) => {
      if (e instanceof Error && /no_slot_overlap|23P01/.test(e.message))
        return fail("Selected slots overlap.", 409);
      if (
        e instanceof Prisma.PrismaClientKnownRequestError &&
        ["P2002", "P2034", "P2004", "P2025", "P2010"].includes(e.code)
      )
        return fail(
          "That record changed or conflicts with another entry. Refresh and try again.",
          409,
        );
      return fail("Update unavailable. Refresh before retrying.", 503);
    });
}
