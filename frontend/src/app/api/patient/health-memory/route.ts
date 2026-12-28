import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import { callGeminiJson, redactPii } from "@/lib/gemini";
import { prisma } from "@/lib/prisma";
import type { SignedRxDocument } from "@/lib/rx-signing";

const querySchema = z.object({
  question: z.string().trim().min(3).max(320),
});

interface HealthMemoryCitation {
  id: number;
  kind: "PROFILE" | "CHECK" | "PRESCRIPTION";
  title: string;
  date: string;
  excerpt: string;
}

interface HealthMemoryAnswer {
  answer: string;
  highlights: string[];
  disclaimer: string;
}

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 3);
}

function scoreMatch(queryTokens: string[], docText: string): number {
  if (queryTokens.length === 0) return 1;
  const hay = docText.toLowerCase();
  let score = 0;
  for (const tok of queryTokens) {
    if (hay.includes(tok)) score += 1;
  }
  return score;
}

function parseJsonList(raw: string | null | undefined): string[] {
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

/**
 * Strictly user-scoped Personal Health RAG over the signed-in patient's own records.
 */
export async function POST(req: Request) {
  const actor = await getCareActor();
  if (!actor) return fail("Sign in required.", 401);
  const err = guard(req, actor.id);
  if (err) return err;

  const parsed = querySchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return fail("Enter a question between 3 and 320 characters.");
  }

  const question = parsed.data.question;
  const qTokens = tokenize(question);

  // Strict userId scoping guarantees zero cross-patient data leakage.
  const [profile, checks, visits] = await Promise.all([
    prisma.patientProfile.findUnique({
      where: { userId: actor.id },
      select: {
        preExistingConditions: true,
        allergies: true,
        sex: true,
        updatedAt: true,
      },
    }),
    prisma.symptomCheck.findMany({
      where: { userId: actor.id },
      orderBy: { createdAt: "desc" },
      take: 25,
      select: {
        id: true,
        topCondition: true,
        symptoms: true,
        notes: true,
        severity: true,
        isEmergency: true,
        createdAt: true,
      },
    }),
    prisma.appointment.findMany({
      where: {
        patientId: actor.id,
        prescription: { isNot: null },
      },
      orderBy: { startsAt: "desc" },
      take: 15,
      select: {
        startsAt: true,
        doctor: { select: { fullName: true, specialty: true } },
        prescription: { select: { code: true, approvedAt: true, document: true } },
      },
    }),
  ]);

  const docs: Array<{
    kind: HealthMemoryCitation["kind"];
    title: string;
    date: string;
    text: string;
    excerpt: string;
    score: number;
  }> = [];

  if (profile) {
    const allergies = parseJsonList(profile.allergies);
    const conditions = parseJsonList(profile.preExistingConditions);
    const text = `Profile conditions: ${conditions.join(", ") || "none"}. Allergies: ${allergies.join(", ") || "none"}.`;
    docs.push({
      kind: "PROFILE",
      title: "Health Profile",
      date: profile.updatedAt.toISOString().slice(0, 10),
      text,
      excerpt: text,
      score: scoreMatch(qTokens, text) + (qTokens.some((t) => /allerg|condition|profile|history/.test(t)) ? 2 : 0),
    });
  }

  for (const c of checks) {
    const syms = parseJsonList(c.symptoms);
    const safeNotes = redactPii(c.notes);
    const text = `${c.topCondition} (${c.severity}${c.isEmergency ? ", urgent flag" : ""}). Symptoms: ${syms.join(", ")}. ${safeNotes}`;
    docs.push({
      kind: "CHECK",
      title: `Symptom Check: ${c.topCondition}`,
      date: c.createdAt.toISOString().slice(0, 10),
      text,
      excerpt: `${c.topCondition} · ${c.severity} · ${syms.slice(0, 5).join(", ")}`,
      score: scoreMatch(qTokens, text),
    });
  }

  for (const v of visits) {
    if (!v.prescription) continue;
    const rxDoc = (v.prescription.document ?? {}) as Partial<SignedRxDocument>;
    const meds = Array.isArray(rxDoc.medications)
      ? rxDoc.medications.map((m) => `${m.name} (${m.dose}, ${m.frequency})`).join("; ")
      : "none listed";
    const text = `Prescription ${rxDoc._integrity?.serial ?? v.prescription.code.slice(-8)} by ${v.doctor.fullName} (${v.doctor.specialty ?? "Doctor"}). Diagnosis: ${rxDoc.diagnosis ?? "N/A"}. Medications: ${meds}. Instructions: ${redactPii(rxDoc.instructions ?? "")}.`;
    docs.push({
      kind: "PRESCRIPTION",
      title: `Rx ${rxDoc._integrity?.serial ?? v.prescription.code.slice(-8)}`,
      date: v.prescription.approvedAt.toISOString().slice(0, 10),
      text,
      excerpt: `Diagnosis: ${rxDoc.diagnosis ?? "Recorded"} · ${meds.slice(0, 110)}`,
      score: scoreMatch(qTokens, text),
    });
  }

  if (docs.length === 0) {
    return reply({
      mode: "empty",
      answer:
        "You don’t have any saved symptom checks, profile notes, or prescriptions yet. Run a symptom check or update your profile first.",
      highlights: [],
      citations: [],
      disclaimer:
        "Personal record summary only; always confirm medical decisions with a licensed doctor.",
    });
  }

  // Pick top relevant records (prefer scored hits; fallback to latest 4 if query is broad)
  const sorted = docs
    .slice()
    .sort((a, b) => b.score - a.score || b.date.localeCompare(a.date));
  const picked = sorted.slice(0, 5);
  const citations: HealthMemoryCitation[] = picked.map((d, idx) => ({
    id: idx + 1,
    kind: d.kind,
    title: d.title,
    date: d.date,
    excerpt: d.excerpt,
  }));

  const safeQuestion = redactPii(question);
  const contextText = picked
    .map((d, idx) => `[${idx + 1}] (${d.kind}, ${d.date}) ${d.text}`)
    .join("\n");

  try {
    const ai = await callGeminiJson<HealthMemoryAnswer>({
      systemInstruction: [
        "You are a careful Personal Health Record assistant inside Med-Predict.",
        "Answer the patient's question strictly using ONLY the numbered record snippets provided.",
        "Include inline bracket citations like [1] or [2] after factual claims.",
        "If the records do not contain the answer, clearly say so instead of guessing.",
        "Never diagnose or prescribe.",
        `Return ONLY valid JSON:
{
  "answer": "Concise 2-4 sentence answer with [1], [2] citations",
  "highlights": ["up to 3 short cited bullet points"],
  "disclaimer": "Personal record summary only; always confirm with a licensed doctor."
}`,
      ].join("\n"),
      parts: [{ text: `Question: ${safeQuestion}\n\nPatient Records:\n${contextText}` }],
      temperature: 0.1,
      maxOutputTokens: 900,
    });

    return reply({
      mode: "gemini",
      answer: ai.answer,
      highlights: Array.isArray(ai.highlights) ? ai.highlights.slice(0, 4) : [],
      citations,
      disclaimer:
        ai.disclaimer ||
        "Personal record summary only; always confirm medical decisions with a licensed doctor.",
    });
  } catch {
    const topMatches = picked
      .slice(0, 3)
      .map((d, i) => `[${i + 1}] ${d.title} (${d.date}): ${d.excerpt}`);
    return reply({
      mode: "local_retrieval",
      answer: `Based on your saved Med-Predict records, here are the closest matches for "${safeQuestion}": ${topMatches.join(" | ")}`,
      highlights: topMatches,
      citations,
      disclaimer:
        "Personal record summary only; always confirm medical decisions with a licensed doctor.",
    });
  }
}
