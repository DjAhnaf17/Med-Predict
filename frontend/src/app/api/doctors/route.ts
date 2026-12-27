import { NextRequest, NextResponse } from "next/server";
import { getCurrentUser } from "@/lib/auth";
import { DEMO_DOCTORS, DEMO_DOCTORS_NOTICE } from "@/lib/demo-doctors";

export async function GET(request: NextRequest) {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  const disease = request.nextUrl.searchParams.get("disease")?.trim().toLowerCase();
  const doctors = disease
    ? DEMO_DOCTORS.filter((doc) =>
        doc.conditions_covered.some((c) => c.toLowerCase().includes(disease))
      )
    : DEMO_DOCTORS;

  return NextResponse.json(
    {
      doctors: doctors.length > 0 ? doctors : [DEMO_DOCTORS[DEMO_DOCTORS.length - 1]],
      notice: DEMO_DOCTORS_NOTICE,
    },
    {
      headers: {
        "Cache-Control": "private, max-age=3600, stale-while-revalidate=86400",
      },
    }
  );
}
