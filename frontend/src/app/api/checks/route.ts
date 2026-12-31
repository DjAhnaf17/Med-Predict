import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";

const BACKEND_URL = process.env.BACKEND_API_URL || "http://127.0.0.1:8000";

const createCheckSchema = z.object({
  symptoms: z
    .array(z.string().trim().min(1).max(80))
    .min(1, "Select at least one symptom.")
    .max(30),
  notes: z.string().trim().max(1000).optional().default(""),
  severity: z
    .enum(["routine", "mild", "moderate", "urgent"])
    .optional()
    .default("mild"),
  top_k: z.number().int().min(1).max(10).optional().default(5),
});

function formatCheck(row: {
  id: string;
  symptoms: string;
  notes: string;
  severity: string;
  topCondition: string;
  predictions: string;
  isEmergency: boolean;
  emergencyReason: string | null;
  createdAt: Date;
}) {
  let symptoms: string[] = [];
  let predictions: { disease: string; probability: number }[] = [];
  try {
    symptoms = JSON.parse(row.symptoms);
  } catch {}
  try {
    predictions = JSON.parse(row.predictions);
  } catch {}
  return {
    id: row.id,
    symptoms,
    notes: row.notes,
    severity: row.severity,
    topCondition: row.topCondition,
    predictions,
    isEmergency: row.isEmergency,
    emergencyReason: row.emergencyReason,
    createdAt: row.createdAt.toISOString(),
  };
}

export async function GET() {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  const rows = await prisma.symptomCheck.findMany({
    where: { userId: user.id },
    orderBy: { createdAt: "desc" },
    take: 50,
  });

  return NextResponse.json({ checks: rows.map(formatCheck) });
}

export async function POST(request: NextRequest) {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  const body = await request.json().catch(() => null);
  const parsed = createCheckSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "Invalid symptom check." },
      { status: 400 }
    );
  }

  let backendData: {
    predictions: { disease: string; probability: number }[];
    recognized_symptoms: string[];
    unrecognized_symptoms: string[];
    is_emergency: boolean;
    emergency_reason: string | null;
    recommended_doctors?: unknown[];
    guideline_chunks?: unknown[];
    clinical_summary?: unknown;
    confidence_tier?: "high" | "moderate" | "low" | null;
    confidence_note?: string | null;
    follow_up_questions?: string[];
    demo_doctors_notice?: string;
    disclaimer: string;
    synthetic_model: boolean;
  };

  try {
    const fetchPredict = () =>
      fetch(`${BACKEND_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed.data),
        cache: "no-store",
        signal: AbortSignal.timeout(75_000),
      });

    let res = await fetchPredict();
    // Retry once if Render free-tier proxy briefly returns 502/503/504 while waking up.
    if (res.status === 502 || res.status === 503 || res.status === 504) {
      await new Promise((resolve) => setTimeout(resolve, 2500));
      res = await fetchPredict();
    }

    const json = await res.json().catch(() => ({}));
    if (!res.ok) {
      return NextResponse.json(
        { error: json.detail ?? "Prediction request failed." },
        { status: res.status }
      );
    }
    backendData = json;
  } catch {
    return NextResponse.json(
      {
        error:
          "Prediction server is waking up or offline. Please retry in a few seconds.",
      },
      { status: 503 }
    );
  }

  const topCondition = backendData.is_emergency
    ? "Emergency Warning"
    : backendData.predictions[0]?.disease ?? "No match";

  const saved = await prisma.symptomCheck.create({
    data: {
      userId: user.id,
      symptoms: JSON.stringify(parsed.data.symptoms),
      notes: parsed.data.notes,
      severity: backendData.is_emergency ? "urgent" : parsed.data.severity,
      topCondition,
      predictions: JSON.stringify(backendData.predictions),
      isEmergency: backendData.is_emergency,
      emergencyReason: backendData.emergency_reason,
    },
  });

  return NextResponse.json(
    {
      check: formatCheck(saved),
      recommendedDoctors: backendData.recommended_doctors ?? [],
      guidelineChunks: backendData.guideline_chunks ?? [],
      clinicalSummary: backendData.clinical_summary ?? null,
      confidenceTier: backendData.confidence_tier ?? null,
      confidenceNote: backendData.confidence_note ?? null,
      followUpQuestions: backendData.follow_up_questions ?? [],
      demoDoctorsNotice:
        backendData.demo_doctors_notice ??
        "Demo specialist profiles and phone numbers are fictional entries for academic showcase only.",
      disclaimer: backendData.disclaimer,
      recognizedSymptoms: backendData.recognized_symptoms,
      unrecognizedSymptoms: backendData.unrecognized_symptoms,
      syntheticModel: backendData.synthetic_model,
    },
    { status: 201 }
  );
}
