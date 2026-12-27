import { getCareActor } from "@/lib/auth";
import { fail, reply } from "@/lib/care";
import { callGeminiJson } from "@/lib/gemini";
import { checkRateLimit } from "@/lib/rate-limit";

const MAX_BYTES = 4 * 1024 * 1024;
const ALLOWED_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
  "application/pdf",
]);

export interface ScanFinding {
  name: string;
  value: string;
  unit: string;
  referenceRange: string;
  status: "normal" | "low" | "high" | "critical";
  explanation: string;
}

export interface ScanMedication {
  name: string;
  dosage: string;
  frequency: string;
  purpose: string;
}

export interface ScanReportResult {
  documentType: "lab_report" | "prescription" | "other";
  summary: string;
  findings: ScanFinding[];
  medications: ScanMedication[];
  redFlags: string[];
  questionsForDoctor: string[];
  disclaimer: string;
}

export async function POST(req: Request) {
  const actor = await getCareActor();
  if (!actor) return fail("Sign in to scan reports.", 401);

  if (!checkRateLimit(`scan:${actor.id}`, 12, 60_000).allowed) {
    return fail("Rate limit reached. Wait a minute before scanning again.", 429);
  }

  let formData: FormData;
  try {
    formData = await req.formData();
  } catch {
    return fail("Expected multipart file upload.", 400);
  }

  const file = formData.get("file");
  const extraContext = String(formData.get("context") ?? "").slice(0, 400);

  if (!(file instanceof File)) {
    return fail("Attach a lab report or prescription image/PDF.", 400);
  }
  if (!ALLOWED_TYPES.has(file.type)) {
    return fail("Supported formats: JPG, PNG, WebP, or PDF.", 400);
  }
  if (file.size === 0 || file.size > MAX_BYTES) {
    return fail("File must be under 4 MB.", 400);
  }

  const bytes = await file.arrayBuffer();
  const base64 = Buffer.from(bytes).toString("base64");

  try {
    const result = await callGeminiJson<ScanReportResult>({
      systemInstruction: [
        "You are a careful medical document explanation assistant inside Med-Predict.",
        "Analyze the attached lab report or prescription image/PDF and return ONLY valid JSON.",
        "NEVER echo patient personal identifiers (full names, phone numbers, addresses, emails, IDs) in any field.",
        "Use calm, clear, non-diagnostic language appropriate for a patient reading their own report.",
        "Schema:",
        `{
  "documentType": "lab_report" | "prescription" | "other",
  "summary": "2-3 sentence plain-English overview",
  "findings": [
    {
      "name": "Test name",
      "value": "Measured value",
      "unit": "Unit or empty string",
      "referenceRange": "Printed range or 'Not listed'",
      "status": "normal" | "low" | "high" | "critical",
      "explanation": "1 short plain-English explanation"
    }
  ],
  "medications": [
    {
      "name": "Medicine name (if prescription)",
      "dosage": "Dose or 'Unclear'",
      "frequency": "Timing or 'Check with doctor'",
      "purpose": "General category/purpose"
    }
  ],
  "redFlags": ["Urgent items worth immediate medical attention, if any"],
  "questionsForDoctor": ["3 concise questions to ask at the appointment"],
  "disclaimer": "Informational summary only; always confirm with a licensed doctor or pharmacist."
}`,
        "If handwriting is unclear, explicitly mark values as 'Unclear' instead of guessing.",
      ].join("\n"),
      parts: [
        {
          inline_data: {
            mime_type: file.type,
            data: base64,
          },
        },
        {
          text: extraContext
            ? `Patient note (do not echo PII): ${extraContext}`
            : "Explain this document clearly in JSON format.",
        },
      ],
      temperature: 0.15,
      maxOutputTokens: 2048,
    });

    return reply({
      ...result,
      findings: Array.isArray(result.findings) ? result.findings.slice(0, 25) : [],
      medications: Array.isArray(result.medications)
        ? result.medications.slice(0, 15)
        : [],
      redFlags: Array.isArray(result.redFlags) ? result.redFlags.slice(0, 8) : [],
      questionsForDoctor: Array.isArray(result.questionsForDoctor)
        ? result.questionsForDoctor.slice(0, 6)
        : [],
      disclaimer:
        result.disclaimer ||
        "Informational summary only; always confirm with a licensed doctor or pharmacist.",
    });
  } catch (e) {
    return fail(
      e instanceof Error ? e.message : "Could not analyze this document.",
      502,
    );
  }
}
