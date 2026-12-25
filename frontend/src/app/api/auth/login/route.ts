import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { createSessionAndSetCookie, verifyPassword } from "@/lib/auth";
import { checkRateLimit, getClientIp } from "@/lib/rate-limit";
import { loginSchema } from "@/lib/validation";

// Precomputed valid bcrypt hash (cost 12) for constant-ish timing when user does not exist
const DUMMY_HASH =
  "$2b$12$C6UzMDM.H6dfI/f/IKcEe.lY9E9cX1sL2xQ5h6k8j9mN0pQ1rS2tU";

export async function POST(request: NextRequest) {
  try {
    const body = await request.json().catch(() => null);
    if (!body || typeof body !== "object") {
      return NextResponse.json(
        { error: "Invalid request payload." },
        { status: 400 }
      );
    }

    const parsed = loginSchema.safeParse(body);
    if (!parsed.success) {
      const fieldErrors: Record<string, string> = {};
      for (const issue of parsed.error.issues) {
        const key = String(issue.path[0] ?? "form");
        if (!fieldErrors[key]) fieldErrors[key] = issue.message;
      }
      return NextResponse.json(
        {
          error: parsed.error.issues[0]?.message ?? "Please check your inputs.",
          fieldErrors,
        },
        { status: 400 }
      );
    }

    const { email, password, rememberMe } = parsed.data;
    const ip = getClientIp(request.headers);
    const rate = checkRateLimit(`login:${ip}:${email}`, 10, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: "Too many sign-in attempts. Please wait and try again." },
        {
          status: 429,
          headers: { "Retry-After": String(rate.retryAfterSeconds) },
        }
      );
    }

    const user = await prisma.user.findUnique({
      where: { email },
      select: {
        id: true,
        email: true,
        fullName: true,
        role: true,
        passwordHash: true,
        createdAt: true,
      },
    });

    const isValid = await verifyPassword(
      password,
      user?.passwordHash ?? DUMMY_HASH
    );

    if (!user || !isValid) {
      return NextResponse.json(
        { error: "Invalid email or password." },
        { status: 401 }
      );
    }

    const response = NextResponse.json(
      {
        user: {
          id: user.id,
          email: user.email,
          fullName: user.fullName,
          role: user.role,
          createdAt: user.createdAt,
        },
      },
      { status: 200 }
    );

    await createSessionAndSetCookie({
      userId: user.id,
      role: user.role,
      rememberMe,
      request,
      response,
    });

    return response;
  } catch (error) {
    console.error("[auth/login] Unexpected error:", error);
    return NextResponse.json(
      { error: "Something went wrong while signing you in." },
      { status: 500 }
    );
  }
}
