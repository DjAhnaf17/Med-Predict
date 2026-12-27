import { z } from "zod";
import { getCareActor } from "@/lib/auth";
import { fail, guard, reply } from "@/lib/care";
import { prisma } from "@/lib/prisma";
import { generateSymptomReportPdfBuffer } from "@/lib/report-email-pdf";
import { sendSymptomReportPdfEmail } from "@/lib/rx-email";

const bodySchema = z.object({
  toEmail: z.union([z.string().trim().email().max(180), z.literal("")]).optional(),
});

function parseSymptoms(raw: string): string[] {
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : [];
  } catch {
    return [];
  }
}

function parsePredictions(raw: string): { disease: string; probability: number }[] {
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter(
          (v): v is { disease: string; probability: number } =>
            Boolean(v) &&
            typeof v.disease === "string" &&
            typeof v.probability === "number",
        )
      : [];
  } catch {
    return [];
  }
}

export async function POST(
  req: Request,
  context: { params: Promise<{ id: string }> },
) {
  const actor = await getCareActor();
  if (!actor) return fail("Sign in required.", 401);
  const err = guard(req, actor.id);
  if (err) return err;

  const { id } = await context.params;
  if (!id || id.length > 100) return fail("Invalid report ID.", 400);

  const parsed = bodySchema.safeParse(await req.json().catch(() => ({})));
  if (!parsed.success) {
    return fail("Enter a valid email address (or leave blank to use your account email).");
  }

  const report = await prisma.symptomCheck.findUnique({
    where: { id },
    select: {
      id: true,
      userId: true,
      symptoms: true,
      notes: true,
      severity: true,
      topCondition: true,
      predictions: true,
      isEmergency: true,
      emergencyReason: true,
      createdAt: true,
      user: { select: { fullName: true, email: true } },
    },
  });

  if (!report) return fail("Report not found.", 404);
  if (actor.role !== "ADMIN" && report.userId !== actor.id) {
    return fail("Access denied.", 403);
  }

  const recipientEmail =
    (parsed.data.toEmail && parsed.data.toEmail.trim()) || report.user.email;

  try {
    const { buffer, shortRef, filename } = await generateSymptomReportPdfBuffer({
      reportId: report.id,
      patientName: report.user.fullName,
      createdAt: report.createdAt,
      severity: report.severity,
      topCondition: report.topCondition,
      symptoms: parseSymptoms(report.symptoms),
      notes: report.notes,
      predictions: parsePredictions(report.predictions),
      isEmergency: report.isEmergency,
      emergencyReason: report.emergencyReason,
    });

    await sendSymptomReportPdfEmail({
      to: recipientEmail,
      patientName: report.user.fullName,
      shortRef,
      topCondition: report.topCondition,
      severity: report.severity,
      createdAt: report.createdAt,
      pdfBuffer: buffer,
      filename,
      isEmergency: report.isEmergency,
    });

    await prisma.adminAuditLog.create({
      data: {
        actorId: actor.id,
        actorEmail: actor.email,
        action: "REPORT_EMAIL_PDF_SENT",
        targetType: "SYMPTOM_CHECK",
        targetId: shortRef,
        summary: `Emailed symptom report PDF (${filename}) via Gmail SMTP`,
      },
    });

    return reply({
      sent: true,
      to: recipientEmail,
      shortRef,
      filename,
      message: `Report PDF (${filename}) emailed to ${recipientEmail}.`,
    });
  } catch (e) {
    return fail(
      e instanceof Error ? e.message : "Could not email symptom report PDF.",
      502,
    );
  }
}
