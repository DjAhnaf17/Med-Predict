import crypto from "crypto";
import bcrypt from "bcryptjs";
import { SignJWT, jwtVerify, type JWTPayload } from "jose";
import { cookies } from "next/headers";
import type { NextRequest, NextResponse } from "next/server";
import { prisma } from "./prisma";

export const SESSION_COOKIE_NAME = "med_predict_session";
const BCRYPT_ROUNDS = 12;
const SHORT_SESSION_SECONDS = 60 * 60 * 24; // 1 day
const LONG_SESSION_SECONDS = 60 * 60 * 24 * 30; // 30 days

export interface SessionJwtPayload extends JWTPayload {
  sub: string;
  sid: string;
  role: string;
}

function getSecretKey(): Uint8Array {
  const secret = process.env.AUTH_SECRET;
  if (!secret || secret.length < 16) {
    throw new Error(
      "AUTH_SECRET environment variable must be set (minimum 16 characters)."
    );
  }
  return new TextEncoder().encode(secret);
}

export async function hashPassword(password: string): Promise<string> {
  return bcrypt.hash(password, BCRYPT_ROUNDS);
}

export async function verifyPassword(
  password: string,
  hash: string
): Promise<boolean> {
  return bcrypt.compare(password, hash);
}

export async function signSessionToken(payload: {
  userId: string;
  sessionId: string;
  role: string;
  ttlSeconds: number;
}): Promise<string> {
  const now = Math.floor(Date.now() / 1000);
  return new SignJWT({
    sid: payload.sessionId,
    role: payload.role,
  })
    .setProtectedHeader({ alg: "HS256" })
    .setSubject(payload.userId)
    .setIssuedAt(now)
    .setExpirationTime(now + payload.ttlSeconds)
    .sign(getSecretKey());
}

export async function verifySessionToken(
  token: string
): Promise<SessionJwtPayload | null> {
  try {
    const { payload } = await jwtVerify(token, getSecretKey(), {
      algorithms: ["HS256"],
    });
    if (
      typeof payload.sub !== "string" ||
      typeof payload.sid !== "string" ||
      typeof payload.role !== "string"
    ) {
      return null;
    }
    return payload as SessionJwtPayload;
  } catch {
    return null;
  }
}

export function isHttpsRequest(request: NextRequest): boolean {
  const forwardedProto = request.headers
    .get("x-forwarded-proto")
    ?.split(",")[0]
    ?.trim();
  if (forwardedProto) return forwardedProto === "https";
  return request.nextUrl.protocol === "https:";
}

export async function createSessionAndSetCookie(params: {
  userId: string;
  role: string;
  rememberMe: boolean;
  request: NextRequest;
  response: NextResponse;
}): Promise<void> {
  const ttlSeconds = params.rememberMe
    ? LONG_SESSION_SECONDS
    : SHORT_SESSION_SECONDS;
  const opaqueToken = crypto.randomBytes(32).toString("hex");
  const expiresAt = new Date(Date.now() + ttlSeconds * 1000);

  await prisma.session.create({
    data: {
      userId: params.userId,
      token: opaqueToken,
      expiresAt,
    },
  });

  const jwt = await signSessionToken({
    userId: params.userId,
    sessionId: opaqueToken,
    role: params.role,
    ttlSeconds,
  });

  params.response.cookies.set(SESSION_COOKIE_NAME, jwt, {
    httpOnly: true,
    sameSite: "lax",
    secure: isHttpsRequest(params.request),
    path: "/",
    maxAge: ttlSeconds,
  });
}

export async function clearSessionAndCookie(
  request: NextRequest,
  response: NextResponse
): Promise<void> {
  const rawCookie = request.cookies.get(SESSION_COOKIE_NAME)?.value;
  if (rawCookie) {
    const payload = await verifySessionToken(rawCookie);
    if (payload?.sid) {
      await prisma.session
        .deleteMany({ where: { token: payload.sid } })
        .catch(() => {});
    }
  }

  response.cookies.set(SESSION_COOKIE_NAME, "", {
    httpOnly: true,
    sameSite: "lax",
    secure: isHttpsRequest(request),
    path: "/",
    maxAge: 0,
  });
}

export interface SafeUser {
  id: string;
  email: string;
  fullName: string;
  role: string;
  consentAt: Date | null;
  createdAt: Date;
  patientProfile: {
    id: string;
    dateOfBirth: Date | null;
    sex: string | null;
    preExistingConditions: string | null;
    allergies: string | null;
  } | null;
}

export async function getCurrentUser(): Promise<SafeUser | null> {
  const cookieStore = await cookies();
  const rawCookie = cookieStore.get(SESSION_COOKIE_NAME)?.value;
  if (!rawCookie) return null;

  const payload = await verifySessionToken(rawCookie);
  if (!payload) return null;

  const session = await prisma.session.findUnique({
    where: { token: payload.sid },
    include: {
      user: {
        select: {
          id: true,
          email: true,
          fullName: true,
          role: true,
          consentAt: true,
          createdAt: true,
          patientProfile: {
            select: {
              id: true,
              dateOfBirth: true,
              sex: true,
              preExistingConditions: true,
              allergies: true,
            },
          },
        },
      },
    },
  });

  if (!session || session.expiresAt < new Date()) {
    if (session) {
      await prisma.session
        .deleteMany({ where: { id: session.id } })
        .catch(() => {});
    }
    return null;
  }

  return session.user;
}

// Frequent care requests only need the current role and identity.
export async function getCareActor(){
 const raw=(await cookies()).get(SESSION_COOKIE_NAME)?.value;
 const claims=raw?await verifySessionToken(raw):null;
 if(!claims)return null;
 return prisma.user.findFirst({where:{id:claims.sub,sessions:{some:{token:claims.sid,expiresAt:{gt:new Date()}}}},select:{id:true,role:true,email:true,emailAlerts:true}})
}
