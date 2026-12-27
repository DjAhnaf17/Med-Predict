import { PDFDocument, rgb, StandardFonts } from "pdf-lib";

function winAnsiSafe(value: string): string {
  return value
    .replace(/\u2014|\u2013/g, "-")
    .replace(/\u00b7/g, "|")
    .replace(/\u2026/g, "...")
    .replace(/\u2018|\u2019/g, "'")
    .replace(/\u201c|\u201d/g, '"')
    .replace(/[^\x20-\x7E\xA0-\xFF]/g, " ");
}

function wrapText(text: string, maxChars: number): string[] {
  const safe = winAnsiSafe(text);
  const out: string[] = [];
  for (const paragraph of safe.split(/\r?\n/)) {
    const words = paragraph.split(/\s+/).filter(Boolean);
    if (words.length === 0) {
      out.push("");
      continue;
    }
    let line = "";
    for (const word of words) {
      if (word.length > maxChars) {
        if (line) {
          out.push(line);
          line = "";
        }
        for (let i = 0; i < word.length; i += maxChars) {
          out.push(word.slice(i, i + maxChars));
        }
      } else if (!line) {
        line = word;
      } else if (line.length + 1 + word.length <= maxChars) {
        line += ` ${word}`;
      } else {
        out.push(line);
        line = word;
      }
    }
    if (line) out.push(line);
  }
  return out;
}

export interface SymptomReportPdfInput {
  reportId: string;
  patientName: string;
  createdAt: Date;
  severity: string;
  topCondition: string;
  symptoms: string[];
  notes: string;
  predictions: { disease: string; probability: number }[];
  isEmergency: boolean;
  emergencyReason: string | null;
}

export async function generateSymptomReportPdfBuffer(
  input: SymptomReportPdfInput,
): Promise<{ buffer: Buffer; shortRef: string; filename: string }> {
  const shortRef = `MPR-${input.reportId.slice(-8).toUpperCase()}`;
  const pdf = await PDFDocument.create();
  pdf.setTitle(`Med-Predict Symptom Report ${shortRef}`);
  pdf.setAuthor("Med-Predict");
  pdf.setSubject("Symptom Check Report Summary");
  pdf.setProducer("Med-Predict");
  pdf.setCreationDate(input.createdAt);

  const font = await pdf.embedFont(StandardFonts.Helvetica);
  const fontBold = await pdf.embedFont(StandardFonts.HelveticaBold);

  const pageW = 595.28;
  const pageH = 841.89;
  const margin = 44;
  const contentW = pageW - margin * 2;
  const brandBlue = rgb(0.071, 0.275, 0.784);
  const darkInk = rgb(0.059, 0.145, 0.267);
  const mutedInk = rgb(0.35, 0.42, 0.52);
  const softBg = rgb(0.953, 0.969, 0.996);
  const borderCol = rgb(0.84, 0.88, 0.95);
  const dangerBg = rgb(0.996, 0.945, 0.933);
  const dangerInk = rgb(0.651, 0.204, 0.129);
  const warnBg = rgb(1, 0.969, 0.929);
  const warnInk = rgb(0.604, 0.204, 0.071);

  let page = pdf.addPage([pageW, pageH]);
  let y = pageH - margin;

  function drawHeader() {
    page.drawRectangle({
      x: 0,
      y: pageH - 8,
      width: pageW,
      height: 8,
      color: brandBlue,
    });
    page.drawText("Med-Predict", {
      x: margin,
      y: pageH - 48,
      size: 22,
      font: fontBold,
      color: brandBlue,
    });
    page.drawText("SYMPTOM CHECK REPORT", {
      x: margin,
      y: pageH - 66,
      size: 9.5,
      font: fontBold,
      color: darkInk,
    });
    page.drawText(winAnsiSafe(`Report ID: ${shortRef}`), {
      x: pageW - margin - 140,
      y: pageH - 48,
      size: 10,
      font: fontBold,
      color: darkInk,
    });
    page.drawText(
      winAnsiSafe(input.createdAt.toISOString().replace("T", " ").slice(0, 19) + " UTC"),
      {
        x: pageW - margin - 140,
        y: pageH - 64,
        size: 8.5,
        font,
        color: mutedInk,
      },
    );
    page.drawLine({
      start: { x: margin, y: pageH - 82 },
      end: { x: pageW - margin, y: pageH - 82 },
      thickness: 1,
      color: borderCol,
    });
    y = pageH - 108;
  }

  function ensureSpace(heightNeeded: number) {
    if (y - heightNeeded < 68) {
      page = pdf.addPage([pageW, pageH]);
      drawHeader();
    }
  }

  drawHeader();

  // Patient + Top Condition Summary Card
  page.drawRectangle({
    x: margin,
    y: y - 58,
    width: contentW,
    height: 64,
    color: softBg,
    borderColor: borderCol,
    borderWidth: 1,
  });
  page.drawText("PATIENT", {
    x: margin + 12,
    y: y - 10,
    size: 7.5,
    font: fontBold,
    color: brandBlue,
  });
  page.drawText(winAnsiSafe(input.patientName), {
    x: margin + 12,
    y: y - 26,
    size: 11,
    font: fontBold,
    color: darkInk,
  });
  page.drawText(winAnsiSafe(`Severity: ${input.severity.toUpperCase()}`), {
    x: margin + 12,
    y: y - 42,
    size: 8.5,
    font: fontBold,
    color: input.isEmergency ? dangerInk : mutedInk,
  });

  const rightCol = pageW / 2 + 10;
  page.drawText("TOP MATCHED CONDITION", {
    x: rightCol,
    y: y - 10,
    size: 7.5,
    font: fontBold,
    color: brandBlue,
  });
  page.drawText(winAnsiSafe(input.topCondition).slice(0, 34), {
    x: rightCol,
    y: y - 26,
    size: 11,
    font: fontBold,
    color: darkInk,
  });
  page.drawText("Informational estimate only", {
    x: rightCol,
    y: y - 42,
    size: 8,
    font,
    color: mutedInk,
  });
  y -= 84;

  // Emergency banner
  if (input.isEmergency && input.emergencyReason) {
    const lines = wrapText(input.emergencyReason, 84);
    const boxH = lines.length * 13 + 28;
    ensureSpace(boxH + 10);
    page.drawRectangle({
      x: margin,
      y: y - boxH + 10,
      width: contentW,
      height: boxH,
      color: dangerBg,
      borderColor: dangerInk,
      borderWidth: 1,
    });
    page.drawText("RED-FLAG SAFETY NOTICE", {
      x: margin + 12,
      y: y - 4,
      size: 8.5,
      font: fontBold,
      color: dangerInk,
    });
    let ly = y - 19;
    for (const line of lines) {
      page.drawText(line, {
        x: margin + 12,
        y: ly,
        size: 9.2,
        font,
        color: dangerInk,
      });
      ly -= 13;
    }
    y -= boxH + 10;
  }

  // Reported Symptoms
  ensureSpace(40);
  page.drawText("REPORTED SYMPTOMS", {
    x: margin,
    y,
    size: 8.5,
    font: fontBold,
    color: brandBlue,
  });
  y -= 15;
  const symptomsText =
    input.symptoms.length > 0 ? input.symptoms.join(", ") : "None recorded";
  for (const line of wrapText(symptomsText, 90)) {
    ensureSpace(14);
    page.drawText(line, {
      x: margin,
      y,
      size: 9.8,
      font,
      color: darkInk,
    });
    y -= 14;
  }
  y -= 12;

  // Probability Breakdown
  if (input.predictions.length > 0) {
    ensureSpace(40);
    page.drawText("TOP DIFFERENTIAL ESTIMATES", {
      x: margin,
      y,
      size: 8.5,
      font: fontBold,
      color: brandBlue,
    });
    y -= 18;

    const barMaxW = contentW - 190;
    for (const pred of input.predictions.slice(0, 6)) {
      ensureSpace(26);
      const pct = Math.max(
        0,
        Math.min(100, pred.probability <= 1 ? pred.probability * 100 : pred.probability),
      );
      page.drawText(winAnsiSafe(pred.disease).slice(0, 30), {
        x: margin,
        y,
        size: 9.5,
        font: fontBold,
        color: darkInk,
      });
      const barX = margin + 145;
      page.drawRectangle({
        x: barX,
        y: y + 1,
        width: barMaxW,
        height: 8,
        color: rgb(0.91, 0.94, 0.99),
      });
      page.drawRectangle({
        x: barX,
        y: y + 1,
        width: Math.max(4, (barMaxW * pct) / 100),
        height: 8,
        color: brandBlue,
      });
      page.drawText(`${pct.toFixed(1)}%`, {
        x: pageW - margin - 38,
        y,
        size: 9,
        font: fontBold,
        color: brandBlue,
      });
      y -= 22;
    }
    y -= 6;
  }

  // Notes
  if (input.notes.trim()) {
    ensureSpace(40);
    page.drawText("PATIENT NOTES", {
      x: margin,
      y,
      size: 8.5,
      font: fontBold,
      color: brandBlue,
    });
    y -= 15;
    for (const line of wrapText(input.notes, 90)) {
      ensureSpace(14);
      page.drawText(line, {
        x: margin,
        y,
        size: 9.5,
        font,
        color: darkInk,
      });
      y -= 13.5;
    }
    y -= 12;
  }

  // Disclaimer Box
  ensureSpace(46);
  page.drawRectangle({
    x: margin,
    y: y - 34,
    width: contentW,
    height: 40,
    color: warnBg,
    borderColor: rgb(0.99, 0.84, 0.67),
    borderWidth: 0.75,
  });
  page.drawText(
    "For informational use only. This report is NOT a medical diagnosis. Always consult a licensed doctor.",
    {
      x: margin + 12,
      y: y - 16,
      size: 8.5,
      font: fontBold,
      color: warnInk,
    },
  );

  // Footer
  const pages = pdf.getPages();
  pages.forEach((p, idx) => {
    p.drawLine({
      start: { x: margin, y: 46 },
      end: { x: pageW - margin, y: 46 },
      thickness: 0.5,
      color: borderCol,
    });
    p.drawText("Generated by Med-Predict | Confidential patient summary", {
      x: margin,
      y: 30,
      size: 7.5,
      font,
      color: mutedInk,
    });
    p.drawText(`Page ${idx + 1} of ${pages.length}`, {
      x: pageW - margin - 52,
      y: 30,
      size: 7.5,
      font,
      color: mutedInk,
    });
  });

  const saved = await pdf.save();
  return {
    buffer: Buffer.from(saved),
    shortRef,
    filename: `Med-Predict-${shortRef}.pdf`,
  };
}
