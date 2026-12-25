import { NextResponse } from "next/server";
import { getCurrentUser } from "@/lib/auth";

const BACKEND_URL = process.env.BACKEND_API_URL || "http://127.0.0.1:8000";

export async function GET() {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  try {
    const res = await fetch(`${BACKEND_URL}/symptoms`, {
      cache: "no-store",
    });
    if (!res.ok) {
      return NextResponse.json(
        { error: "Unable to load symptoms from prediction server." },
        { status: res.status }
      );
    }
    const data = await res.json();
    return NextResponse.json({ symptoms: data.symptoms ?? [] });
  } catch {
    return NextResponse.json(
      { error: "Prediction server is offline. Start FastAPI on port 8000." },
      { status: 503 }
    );
  }
}
