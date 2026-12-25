import { NextRequest, NextResponse } from "next/server";
import {
  clearSessionAndCookie,
  SESSION_COOKIE_NAME,
  verifySessionToken,
} from "@/lib/auth";
import { prisma } from "@/lib/prisma";

export async function POST(request: NextRequest) {
  const rawCookie = request.cookies.get(SESSION_COOKIE_NAME)?.value;
  if (rawCookie) {
    const payload = await verifySessionToken(rawCookie);
    if (payload?.sub) {
      // Remove any pending/old OTP challenges for this user on logout
      await prisma.emailOtp
        .deleteMany({ where: { userId: payload.sub } })
        .catch(() => {});
    }
  }

  const response = NextResponse.json({ success: true }, { status: 200 });
  response.headers.set("Cache-Control", "no-store, max-age=0");
  await clearSessionAndCookie(request, response);
  return response;
}
