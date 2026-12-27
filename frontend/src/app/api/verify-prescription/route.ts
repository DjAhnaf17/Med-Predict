import { prisma } from "@/lib/prisma";
import { reply, fail } from "@/lib/care";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";
export async function POST(req: Request) {
  if (!checkRateLimit("rx:" + getClientIp(req.headers), 30, 60000).allowed)
    return fail("Try again later.", 429);
  const code = (await req.json().catch(() => null))?.code;
  if (typeof code !== "string" || !/^[0-9a-f]{64}$/.test(code))
    return fail("Unrecognized reference.", 404);
  const rx = await prisma.prescription.findUnique({
    where: { code },
    select: { approvedAt: true },
  });
  return rx
    ? reply({ reference: code.slice(-12), approvedAt: rx.approvedAt })
    : fail("Unrecognized reference.", 404);
}
