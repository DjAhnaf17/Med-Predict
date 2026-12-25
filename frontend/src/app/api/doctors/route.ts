import { NextRequest, NextResponse } from "next/server";
import { getCurrentUser } from "@/lib/auth";

const BACKEND_URL = process.env.BACKEND_API_URL || "http://127.0.0.1:8000";

export async function GET(request: NextRequest) {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  const disease = request.nextUrl.searchParams.get("disease");
  const qs = disease ? `?disease=${encodeURIComponent(disease)}` : "";

  try {
    const res = await fetch(`${BACKEND_URL}/doctors${qs}`, {
      cache: "no-store",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      return NextResponse.json(
        { error: data.detail ?? "Unable to load specialists." },
        { status: res.status }
      );
    }
    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      { error: "Backend server is offline. Start FastAPI on port 8000." },
      { status: 503 }
    );
  }
}
