import { NextRequest, NextResponse } from "next/server";
import { clearSessionAndCookie } from "@/lib/auth";

export async function POST(request: NextRequest) {
  const response = NextResponse.json({ success: true }, { status: 200 });
  await clearSessionAndCookie(request, response);
  return response;
}
