import { NextRequest, NextResponse } from "next/server";
import { jwtVerify } from "jose";

const SESSION_COOKIE_NAME = "med_predict_session";
const VALID_ROLES = new Set(["PATIENT", "DOCTOR", "ADMIN"]);

async function readVerifiedClaims(
  request: NextRequest
): Promise<{ sub: string; sid: string; role: string } | null> {
  const token = request.cookies.get(SESSION_COOKIE_NAME)?.value;
  const secret = process.env.AUTH_SECRET;
  if (!token || !secret || secret.length < 16) return null;

  try {
    const { payload } = await jwtVerify(
      token,
      new TextEncoder().encode(secret),
      { algorithms: ["HS256"] }
    );
    if (
      typeof payload.sub !== "string" ||
      typeof payload.sid !== "string" ||
      typeof payload.role !== "string" ||
      !VALID_ROLES.has(payload.role)
    ) {
      return null;
    }
    return { sub: payload.sub, sid: payload.sid, role: payload.role };
  } catch {
    return null;
  }
}

function applySecurityHeaders(response: NextResponse): NextResponse {
  response.headers.set("Cache-Control", "no-store, max-age=0");
  response.headers.set("X-Frame-Options", "DENY");
  response.headers.set("X-Content-Type-Options", "nosniff");
  response.headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
  response.headers.set(
    "Permissions-Policy",
    "camera=(self), microphone=(self), geolocation=(self)"
  );
  return response;
}

export async function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;
  const claims = await readVerifiedClaims(request);

  // Public sign-in links always render, even when another tab has a session.
  // Never delete shared cookies on navigation or prefetch.
  if (!claims) {
    const loginUrl = new URL(
      pathname === "/doctor" ? "/doctor/login" : "/login",
      request.url
    );
    loginUrl.searchParams.set("next", pathname);
    return applySecurityHeaders(NextResponse.redirect(loginUrl));
  }

  // Strict edge role gates before protected pages even execute database queries.
  if (pathname.startsWith("/admin") && claims.role !== "ADMIN") {
    return applySecurityHeaders(
      NextResponse.redirect(new URL("/dashboard", request.url))
    );
  }
  if (pathname === "/doctor" && claims.role !== "DOCTOR") {
    return applySecurityHeaders(
      NextResponse.redirect(new URL("/dashboard", request.url))
    );
  }

  return applySecurityHeaders(NextResponse.next());
}

export const config = {
  matcher: ["/dashboard/:path*", "/admin/:path*", "/reports/:path*", "/doctor"],
};
