import { NextResponse } from "next/server";
import { getCurrentUser } from "@/lib/auth";

const BACKEND_URL = process.env.BACKEND_API_URL || "http://127.0.0.1:8000";
const CACHE_TTL_MS = 60 * 60 * 1000; // 1 hour

let symptomsCache: { symptoms: string[]; expiresAt: number } | null = null;

export async function GET() {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  const now = Date.now();
  if (symptomsCache && symptomsCache.expiresAt > now) {
    return NextResponse.json(
      { symptoms: symptomsCache.symptoms, cached: true },
      {
        headers: {
          "Cache-Control": "private, max-age=3600, stale-while-revalidate=86400",
        },
      }
    );
  }

  try {
    const res = await fetch(`${BACKEND_URL}/symptoms`, {
      cache: "no-store",
      signal: AbortSignal.timeout(45_000),
    });
    if (!res.ok) {
      return NextResponse.json(
        { error: "Unable to load symptoms from prediction server." },
        { status: res.status }
      );
    }
    const data = await res.json();
    const list = Array.isArray(data.symptoms) ? data.symptoms : [];
    if (list.length > 0) {
      symptomsCache = { symptoms: list, expiresAt: now + CACHE_TTL_MS };
    }
    return NextResponse.json(
      { symptoms: list },
      {
        headers: {
          "Cache-Control": "private, max-age=3600, stale-while-revalidate=86400",
        },
      }
    );
  } catch {
    // Serve stale cached vocabulary if Render is temporarily waking up.
    if (symptomsCache && symptomsCache.symptoms.length > 0) {
      return NextResponse.json(
        { symptoms: symptomsCache.symptoms, cached: true, stale: true },
        {
          headers: {
            "Cache-Control": "private, max-age=300",
          },
        }
      );
    }
    return NextResponse.json(
      { error: "Prediction server is offline. Start FastAPI on port 8000." },
      { status: 503 }
    );
  }
}
