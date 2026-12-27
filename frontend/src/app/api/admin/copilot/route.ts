import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import { callGeminiJson, redactPii } from "@/lib/gemini";
import { prisma } from "@/lib/prisma";

const querySchema = z.object({
  question: z.string().trim().min(3).max(400),
});

interface CopilotResponse {
  answer: string;
  highlights: string[];
  chartTitle: string;
  chartData: { label: string; value: number }[];
  suggestedActions: string[];
}

function parseStrings(raw: string): string[] {
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : [];
  } catch {
    return [];
  }
}

export async function POST(req: Request) {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);
  const err = guard(req, actor.id);
  if (err) return err;

  const parsed = querySchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Ask a concise operational question (3–400 characters).");
  }

  const now = Date.now();
  const d14 = new Date(now - 14 * 86_400_000);
  const d28 = new Date(now - 28 * 86_400_000);

  const [
    totalPatients,
    totalDoctors,
    pendingCreds,
    totalChecks,
    emergencyChecks,
    totalBookings,
    pendingBookings,
    recentChecks,
    priorChecks,
    bookingsByAreaRaw,
    totalPrescriptions,
    revokedPrescriptions,
  ] = await Promise.all([
    prisma.user.count({ where: { role: "PATIENT" } }),
    prisma.user.count({ where: { role: "DOCTOR" } }),
    prisma.doctorCredential.count({ where: { status: "PENDING" } }),
    prisma.symptomCheck.count(),
    prisma.symptomCheck.count({ where: { isEmergency: true } }),
    prisma.demoBooking.count(),
    prisma.demoBooking.count({ where: { status: "PENDING" } }),
    prisma.symptomCheck.findMany({
      where: { createdAt: { gte: d14 } },
      select: { topCondition: true, severity: true, symptoms: true, isEmergency: true },
      take: 400,
    }),
    prisma.symptomCheck.findMany({
      where: { createdAt: { gte: d28, lt: d14 } },
      select: { topCondition: true, severity: true },
      take: 400,
    }),
    prisma.demoBooking.groupBy({
      by: ["area"],
      _count: { area: true },
      orderBy: { _count: { area: "desc" } },
      take: 8,
    }),
    prisma.prescription.count(),
    prisma.adminAuditLog.count({
      where: { action: "PRESCRIPTION_REVOKED", targetType: "PRESCRIPTION" },
    }),
  ]);

  const countMap = (items: string[]) => {
    const map = new Map<string, number>();
    for (const item of items) {
      const k = item.trim();
      if (!k) continue;
      map.set(k, (map.get(k) ?? 0) + 1);
    }
    return [...map.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8)
      .map(([label, value]) => ({ label, value }));
  };

  const topConditions14d = countMap(recentChecks.map((c) => c.topCondition));
  const topSymptoms14d = countMap(recentChecks.flatMap((c) => parseStrings(c.symptoms)));
  const severityCounts = countMap(recentChecks.map((c) => c.severity));
  const priorConditions = countMap(priorChecks.map((c) => c.topCondition));
  const topAreas = bookingsByAreaRaw.map((b) => ({
    label: b.area,
    value: b._count.area,
  }));

  // Strictly aggregated, zero-PII operational snapshot.
  const snapshot = {
    totals: {
      patients: totalPatients,
      doctors: totalDoctors,
      pendingDoctorCredentials: pendingCreds,
      symptomChecks: totalChecks,
      emergencyFlaggedChecks: emergencyChecks,
      demoBookings: totalBookings,
      pendingBookings,
      prescriptionsIssued: totalPrescriptions,
      prescriptionsRevoked: revokedPrescriptions,
    },
    last14Days: {
      checkCount: recentChecks.length,
      emergencyCount: recentChecks.filter((c) => c.isEmergency).length,
      topConditions: topConditions14d,
      topSymptoms: topSymptoms14d,
      severityBreakdown: severityCounts,
    },
    prior14Days: {
      checkCount: priorChecks.length,
      topConditions: priorConditions,
    },
    bookingsByChennaiArea: topAreas,
  };

  const safeQuestion = redactPii(parsed.data.question);

  try {
    const ai = await callGeminiJson<CopilotResponse>({
      systemInstruction: [
        "You are an AI Clinical Operations Copilot for the Med-Predict Admin dashboard.",
        "Answer ONLY from the provided anonymized aggregate snapshot. Never invent numbers.",
        "Return ONLY valid JSON matching this schema:",
        `{
  "answer": "Clear 2-4 sentence executive answer grounded in exact counts",
  "highlights": ["3 crisp KPI bullets"],
  "chartTitle": "Short title for chartData",
  "chartData": [{"label": "string", "value": 0}],
  "suggestedActions": ["2-3 practical next steps for admin"]
}`,
      ].join("\n"),
      parts: [
        {
          text: JSON.stringify({
            question: safeQuestion,
            snapshot,
          }),
        },
      ],
      temperature: 0.15,
      maxOutputTokens: 1200,
    });

    return reply({
      ...ai,
      mode: "gemini",
      chartData: Array.isArray(ai.chartData)
        ? ai.chartData
            .filter(
              (d) =>
                d &&
                typeof d.label === "string" &&
                typeof d.value === "number" &&
                Number.isFinite(d.value),
            )
            .slice(0, 8)
        : topConditions14d.slice(0, 6),
    });
  } catch {
    // Deterministic local analytics fallback when Gemini quota/key is unavailable.
    return reply({
      mode: "local_analytics",
      answer: `Across Med-Predict, there are ${totalPatients} patients, ${totalDoctors} doctors, ${totalChecks} symptom checks (${emergencyChecks} flagged urgent/emergency), and ${totalBookings} specialist bookings (${pendingBookings} pending). In the last 14 days, ${recentChecks.length} checks were recorded versus ${priorChecks.length} in the prior 14 days.`,
      highlights: [
        `Pending doctor verifications: ${pendingCreds}`,
        `Issued prescriptions: ${totalPrescriptions} (${revokedPrescriptions} revoked)`,
        `Top recent condition: ${topConditions14d[0]?.label ?? "None yet"} (${topConditions14d[0]?.value ?? 0})`,
      ],
      chartTitle:
        topConditions14d.length > 0
          ? "Top Conditions (Last 14 Days)"
          : "Bookings by Chennai Area",
      chartData:
        topConditions14d.length > 0 ? topConditions14d.slice(0, 6) : topAreas.slice(0, 6),
      suggestedActions: [
        pendingCreds > 0
          ? `Review ${pendingCreds} pending doctor credential(s).`
          : "Doctor verification queue is clear.",
        pendingBookings > 0
          ? `Confirm or assign ${pendingBookings} pending appointment booking(s).`
          : "All specialist booking requests are handled.",
      ],
    });
  }
}
