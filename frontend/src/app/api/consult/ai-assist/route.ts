import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import { visitAccess } from "@/lib/consult";
import { callGeminiJson, redactPii } from "@/lib/gemini";
import { prisma } from "@/lib/prisma";

const assistSchema = z.discriminatedUnion("mode", [
  z.object({
    mode: z.literal("brief"),
    visitId: z.string().trim().min(1).max(100),
  }),
  z.object({
    mode: z.literal("soap"),
    visitId: z.string().trim().min(1).max(100),
    rawNotes: z.string().trim().min(3).max(6000),
  }),
]);

export interface PreVisitBrief {
  chiefComplaint: string;
  timelineHighlights: string[];
  allergyAlerts: string[];
  riskFlags: string[];
  suggestedQuestions: string[];
  differentialHints: string[];
}

export interface SoapDraft {
  subjective: string;
  objective: string;
  assessment: string;
  plan: string;
  icd10Suggestions: string[];
  formattedNote: string;
}

function parseJsonStrings(raw: string | null | undefined): string[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : [];
  } catch {
    return raw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }
}

function ageFromDob(dob: Date | null | undefined): string {
  if (!dob) return "Unknown";
  const diff = Date.now() - dob.getTime();
  const years = Math.floor(diff / (365.25 * 86_400_000));
  return years > 0 && years < 120 ? `${years} yrs` : "Unknown";
}

export async function POST(req: Request) {
  const doctor = await getCareActor();
  if (doctor?.role !== "DOCTOR") {
    return fail("Doctor access required.", 403);
  }
  const err = guard(req, doctor.id);
  if (err) return err;

  const parsed = assistSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Invalid AI assist request.");
  }

  const visit = await prisma.appointment.findFirst({
    where: {
      ...visitAccess(parsed.data.visitId, doctor),
      status: { in: ["ACCEPTED", "COMPLETED"] },
    },
    select: {
      id: true,
      patientId: true,
      startsAt: true,
      report: {
        select: {
          symptoms: true,
          notes: true,
          severity: true,
          topCondition: true,
          isEmergency: true,
          emergencyReason: true,
          createdAt: true,
        },
      },
      patient: {
        select: {
          patientProfile: {
            select: {
              dateOfBirth: true,
              sex: true,
              preExistingConditions: true,
              allergies: true,
            },
          },
        },
      },
      messages: {
        orderBy: { createdAt: "desc" },
        take: 10,
        select: { text: true, senderId: true },
      },
    },
  });

  if (!visit) return fail("Visit unavailable.", 404);

  const profile = visit.patient.patientProfile;
  const allergies = parseJsonStrings(profile?.allergies);
  const conditions = parseJsonStrings(profile?.preExistingConditions);

  try {
    if (parsed.data.mode === "brief") {
      const recentChecks = await prisma.symptomCheck.findMany({
        where: { userId: visit.patientId },
        orderBy: { createdAt: "desc" },
        take: 5,
        select: {
          symptoms: true,
          topCondition: true,
          severity: true,
          isEmergency: true,
          createdAt: true,
        },
      });

      const anonymizedContext = {
        demographics: {
          age: ageFromDob(profile?.dateOfBirth),
          sex: profile?.sex || "Unspecified",
        },
        allergies,
        preExistingConditions: conditions,
        linkedCheck: visit.report
          ? {
              date: visit.report.createdAt.toISOString().slice(0, 10),
              severity: visit.report.severity,
              topCondition: visit.report.topCondition,
              symptoms: parseJsonStrings(visit.report.symptoms),
              notes: redactPii(visit.report.notes),
              isEmergency: visit.report.isEmergency,
              emergencyReason: visit.report.emergencyReason,
            }
          : null,
        recentHistory: recentChecks.map((c) => ({
          date: c.createdAt.toISOString().slice(0, 10),
          topCondition: c.topCondition,
          severity: c.severity,
          symptoms: parseJsonStrings(c.symptoms),
          isEmergency: c.isEmergency,
        })),
        recentMessages: visit.messages
          .slice()
          .reverse()
          .map((m) => ({
            role: m.senderId === doctor.id ? "doctor" : "patient",
            text: redactPii(m.text).slice(0, 240),
          })),
      };

      const brief = await callGeminiJson<PreVisitBrief>({
        systemInstruction: [
          "You are a concise clinical pre-visit briefing copilot for a licensed doctor.",
          "Return ONLY valid JSON summarizing the anonymized patient intake packet so the doctor can scan it in 10 seconds.",
          "Never fabricate vitals or lab numbers that are absent.",
          `Schema:
{
  "chiefComplaint": "1 crisp sentence",
  "timelineHighlights": ["up to 4 bullet strings"],
  "allergyAlerts": ["allergies or 'None documented'"],
  "riskFlags": ["red flags or comorbidities worth watching"],
  "suggestedQuestions": ["3 targeted history questions to ask first"],
  "differentialHints": ["2-4 differential considerations for clinician review"]
}`,
        ].join("\n"),
        parts: [{ text: JSON.stringify(anonymizedContext) }],
        temperature: 0.2,
        maxOutputTokens: 1200,
      });

      return reply({ mode: "brief", brief });
    }

    const sanitizedNotes = redactPii(parsed.data.rawNotes);
    const soap = await callGeminiJson<SoapDraft>({
      systemInstruction: [
        "You are a medical scribe assistant helping a doctor structure their own rough notes into a draft SOAP note.",
        "Return ONLY valid JSON. Do NOT invent vitals, lab findings, or diagnoses not implied by the notes; write 'Not documented' where missing.",
        `Schema:
{
  "subjective": "Chief complaint, history, symptoms from doctor input",
  "objective": "Exam/vitals documented, or 'Not documented'",
  "assessment": "Working clinical impression (draft for doctor review)",
  "plan": "Tests, advice, medications, follow-up plan",
  "icd10Suggestions": ["Optional 1-3 possible ICD-10 labels for review"],
  "formattedNote": "Clean multi-section SOAP note ready to edit inside Private Clinical Notes"
}`,
      ].join("\n"),
      parts: [
        {
          text: JSON.stringify({
            allergies,
            preExistingConditions: conditions,
            linkedTopCondition: visit.report?.topCondition ?? null,
            doctorRawNotes: sanitizedNotes,
          }),
        },
      ],
      temperature: 0.15,
      maxOutputTokens: 1400,
    });

    return reply({ mode: "soap", soap });
  } catch (e) {
    return fail(
      e instanceof Error ? e.message : "AI assist unavailable right now.",
      502,
    );
  }
}
