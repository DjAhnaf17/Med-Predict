import { PDFDocument, rgb, StandardFonts } from "pdf-lib";
import QRCode from "qrcode";
import type { SignedRxDocument } from "./rx-signing";

/**
 * pdf-lib StandardFonts use WinAnsi encoding; replace unsupported glyphs cleanly.
 */
function winAnsiSafe(value: string): string {
  return value
    .replace(/\u2014|\u2013/g, "-")
    .replace(/\u00b7/g, "|")
    .replace(/\u2026/g, "...")
    .replace(/\u2018|\u2019/g, "'")
    .replace(/\u201c|\u201d/g, '"')
    .replace(/[^\x20-\x7E\xA0-\xFF]/g, " ");
}

function wrapText(
  text: string,
  maxChars: number,
): string[] {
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

export async function generateSignedRxPdfBuffer(params: {
  code: string;
  approvedAt: Date;
  document: Partial<SignedRxDocument>;
  verifyUrl: string;
}): Promise<{ buffer: Buffer; serial: string; filename: string }> {
  const { code, approvedAt, document: doc, verifyUrl } = params;
  const integrity = doc._integrity;
  const serial =
    integrity?.serial ||
    `MPX-${approvedAt.getUTCFullYear()}-${code.slice(-8).toUpperCase()}`;

  const pdf = await PDFDocument.create();
  pdf.setTitle(`Med-Predict Prescription ${serial}`);
  pdf.setAuthor(winAnsiSafe(doc.doctor || "Med-Predict"));
  pdf.setSubject("Signed Demo Prescription PDF");
  pdf.setProducer("Med-Predict");
  pdf.setCreationDate(approvedAt);

  const font = await pdf.embedFont(StandardFonts.Helvetica);
  const fontBold = await pdf.embedFont(StandardFonts.HelveticaBold);
  const fontMono = await pdf.embedFont(StandardFonts.Courier);

  const qrPng = await QRCode.toBuffer(verifyUrl, {
    type: "png",
    width: 240,
    margin: 2,
    color: { dark: "#0f2544", light: "#ffffff" },
  });
  const qrImage = await pdf.embedPng(qrPng);

  const pageW = 595.28; // A4 pt
  const pageH = 841.89;
  const margin = 44;
  const contentW = pageW - margin * 2;
  const brandBlue = rgb(0.071, 0.275, 0.784);
  const darkInk = rgb(0.059, 0.145, 0.267);
  const mutedInk = rgb(0.35, 0.42, 0.52);
  const warnInk = rgb(0.604, 0.204, 0.071);
  const greenInk = rgb(0.024, 0.373, 0.275);
  const softBg = rgb(0.953, 0.969, 0.996);
  const borderCol = rgb(0.84, 0.88, 0.95);

  let page = pdf.addPage([pageW, pageH]);
  let y = pageH - margin;

  function drawHeader(isFirstPage: boolean) {
    // Top accent bar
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
    page.drawText("DEMO ONLY | NOT VALID FOR DISPENSING", {
      x: margin,
      y: pageH - 66,
      size: 9.5,
      font: fontBold,
      color: warnInk,
    });
    page.drawText(winAnsiSafe(`Serial: ${serial}   |   Ref: ${code.slice(-12)}`), {
      x: margin,
      y: pageH - 84,
      size: 9.5,
      font: fontBold,
      color: darkInk,
    });
    page.drawText(
      winAnsiSafe(`Issued: ${approvedAt.toISOString().replace("T", " ").slice(0, 19)} UTC`),
      {
        x: margin,
        y: pageH - 99,
        size: 8.5,
        font,
        color: mutedInk,
      },
    );
    if (integrity?.expiresAt) {
      page.drawText(
        winAnsiSafe(`Valid until: ${integrity.expiresAt.slice(0, 10)}   |   HMAC-SHA256 Signed`),
        {
          x: margin,
          y: pageH - 113,
          size: 8.5,
          font,
          color: greenInk,
        },
      );
    }

    if (isFirstPage) {
      const qrSize = 90;
      page.drawRectangle({
        x: pageW - margin - qrSize - 6,
        y: pageH - 122,
        width: qrSize + 12,
        height: qrSize + 12,
        borderColor: borderCol,
        borderWidth: 1,
        color: rgb(1, 1, 1),
      });
      page.drawImage(qrImage, {
        x: pageW - margin - qrSize,
        y: pageH - 116,
        width: qrSize,
        height: qrSize,
      });
      page.drawText("Scan QR to verify", {
        x: pageW - margin - qrSize + 6,
        y: pageH - 134,
        size: 7.5,
        font,
        color: mutedInk,
      });
    }

    page.drawLine({
      start: { x: margin, y: pageH - 144 },
      end: { x: pageW - margin, y: pageH - 144 },
      thickness: 1,
      color: borderCol,
    });
    y = pageH - 166;
  }

  function ensureSpace(heightNeeded: number) {
    if (y - heightNeeded < 68) {
      page = pdf.addPage([pageW, pageH]);
      drawHeader(false);
    }
  }

  drawHeader(true);

  // Doctor & Patient card
  page.drawRectangle({
    x: margin,
    y: y - 62,
    width: contentW,
    height: 68,
    color: softBg,
    borderColor: borderCol,
    borderWidth: 1,
  });
  page.drawText("DOCTOR", {
    x: margin + 12,
    y: y - 10,
    size: 7.5,
    font: fontBold,
    color: brandBlue,
  });
  page.drawText(
    winAnsiSafe(
      `${doc.doctor || "Doctor"}${doc.specialty ? ` (${doc.specialty})` : ""}`,
    ),
    {
      x: margin + 12,
      y: y - 24,
      size: 10.5,
      font: fontBold,
      color: darkInk,
    },
  );
  page.drawText(
    winAnsiSafe(`Reg: ${doc.authority || "N/A"} | ${doc.registration || "N/A"}`),
    {
      x: margin + 12,
      y: y - 38,
      size: 8.5,
      font,
      color: mutedInk,
    },
  );

  const rightCol = pageW / 2 + 12;
  page.drawText("PATIENT", {
    x: rightCol,
    y: y - 10,
    size: 7.5,
    font: fontBold,
    color: brandBlue,
  });
  page.drawText(winAnsiSafe(doc.patient || "Patient"), {
    x: rightCol,
    y: y - 24,
    size: 10.5,
    font: fontBold,
    color: darkInk,
  });
  page.drawText(
    winAnsiSafe(`Visit Date: ${(doc.date || approvedAt.toISOString()).slice(0, 10)}`),
    {
      x: rightCol,
      y: y - 38,
      size: 8.5,
      font,
      color: mutedInk,
    },
  );
  y -= 86;

  // Diagnosis
  ensureSpace(44);
  page.drawText("DIAGNOSIS", {
    x: margin,
    y,
    size: 8.5,
    font: fontBold,
    color: brandBlue,
  });
  y -= 15;
  for (const line of wrapText(doc.diagnosis || "Not specified", 86)) {
    ensureSpace(16);
    page.drawText(line, {
      x: margin,
      y,
      size: 10.5,
      font: fontBold,
      color: darkInk,
    });
    y -= 15;
  }
  y -= 10;

  // Medications
  ensureSpace(34);
  page.drawText("MEDICATIONS", {
    x: margin,
    y,
    size: 8.5,
    font: fontBold,
    color: brandBlue,
  });
  y -= 16;

  const meds = Array.isArray(doc.medications) ? doc.medications : [];
  meds.forEach((m, idx) => {
    const titleLines = wrapText(`${idx + 1}. ${m.name}`, 78);
    const metaText = `Dose: ${m.dose}   |   Frequency: ${m.frequency}   |   Duration: ${m.duration}`;
    const metaLines = wrapText(metaText, 88);
    const boxH = titleLines.length * 14 + metaLines.length * 13 + 16;
    ensureSpace(boxH + 8);

    page.drawRectangle({
      x: margin,
      y: y - boxH + 10,
      width: contentW,
      height: boxH,
      color: softBg,
      borderColor: borderCol,
      borderWidth: 0.75,
    });

    let ty = y - 2;
    for (const line of titleLines) {
      page.drawText(line, {
        x: margin + 10,
        y: ty,
        size: 10,
        font: fontBold,
        color: darkInk,
      });
      ty -= 14;
    }
    for (const line of metaLines) {
      page.drawText(line, {
        x: margin + 10,
        y: ty,
        size: 8.8,
        font,
        color: mutedInk,
      });
      ty -= 13;
    }
    y -= boxH + 8;
  });

  // Instructions
  if (doc.instructions) {
    ensureSpace(36);
    y -= 4;
    page.drawText("INSTRUCTIONS", {
      x: margin,
      y,
      size: 8.5,
      font: fontBold,
      color: brandBlue,
    });
    y -= 14;
    for (const line of wrapText(doc.instructions, 90)) {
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
  }

  // Follow-up
  if (doc.followUp) {
    ensureSpace(28);
    y -= 8;
    page.drawText(winAnsiSafe(`FOLLOW-UP DATE: ${doc.followUp}`), {
      x: margin,
      y,
      size: 9.5,
      font: fontBold,
      color: brandBlue,
    });
    y -= 18;
  }

  // Integrity fingerprint block
  if (integrity?.contentHash) {
    ensureSpace(48);
    y -= 6;
    page.drawLine({
      start: { x: margin, y },
      end: { x: pageW - margin, y },
      thickness: 0.75,
      color: borderCol,
    });
    y -= 14;
    page.drawText("CRYPTOGRAPHIC INTEGRITY (HMAC-SHA256)", {
      x: margin,
      y,
      size: 7.5,
      font: fontBold,
      color: greenInk,
    });
    y -= 12;
    page.drawText(winAnsiSafe(`SHA-256: ${integrity.contentHash}`), {
      x: margin,
      y,
      size: 7.5,
      font: fontMono,
      color: mutedInk,
    });
    y -= 12;
  }

  // Page numbers & footer on every page
  const pages = pdf.getPages();
  pages.forEach((p, index) => {
    p.drawLine({
      start: { x: margin, y: 46 },
      end: { x: pageW - margin, y: 46 },
      thickness: 0.5,
      color: borderCol,
    });
    p.drawText(
      "Med-Predict Academic Demo | Verify authenticity online using the QR code above.",
      {
        x: margin,
        y: 30,
        size: 7.5,
        font,
        color: mutedInk,
      },
    );
    p.drawText(`Page ${index + 1} of ${pages.length}`, {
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
    serial,
    filename: `Med-Predict-${serial}.pdf`,
  };
}
