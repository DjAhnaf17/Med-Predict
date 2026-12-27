import { PDFDocument } from "pdf-lib";
import QRCode from "qrcode";
import type { Rx } from "@/components/Consultation";

// Render using system fonts so names and instructions support non-Latin scripts.
export async function download(rx: Rx) {
  const pdf = await PDFDocument.create();
  const canvas = document.createElement("canvas");
  canvas.width = 1240;
  canvas.height = 1754;
  const c = canvas.getContext("2d")!;
  const qr = document.createElement("canvas");
  await QRCode.toCanvas(
    qr,
    location.origin + "/verify-prescription#" + rx.code,
    { width: 230, margin: 4 },
  );
  const d = rx.document;
  const integrity = d._integrity;
  let y = 0;
  function header() {
    c.fillStyle = "white";
    c.fillRect(0, 0, 1240, 1754);
    c.fillStyle = "#1246c8";
    c.font = "bold 43px sans-serif";
    c.fillText("Med-Predict", 80, 96);
    c.fillStyle = "#9a3412";
    c.font = "bold 24px sans-serif";
    c.fillText("DEMO ONLY · NOT VALID FOR DISPENSING", 80, 145);
    c.fillStyle = "#0f2544";
    c.font = "23px sans-serif";
    c.fillText("Approved " + new Date(rx.approvedAt).toISOString(), 80, 192);
    c.fillText(
      "Serial " +
        (integrity?.serial ?? "MPX-LEGACY") +
        " · Ref " +
        rx.code.slice(-12),
      80,
      230,
    );
    if (integrity?.contentHash) {
      c.fillStyle = "#065f46";
      c.font = "20px monospace";
      c.fillText(
        "HMAC-SHA256 · " + integrity.contentHash.slice(0, 24) + "…",
        80,
        268,
      );
      if (integrity.expiresAt) {
        c.fillStyle = "#475569";
        c.font = "19px sans-serif";
        c.fillText(
          "Valid until " + integrity.expiresAt.slice(0, 10) + " · Scan QR to verify",
          80,
          302,
        );
      }
    }
    c.drawImage(qr, 932, 52);
    y = 360;
  }
  async function add() {
    c.font = "24px sans-serif";
    c.fillText("Page " + (pdf.getPageCount() + 1), 80, 1688);
    const image = await pdf.embedPng(canvas.toDataURL("image/png"));
    pdf
      .addPage([620, 877])
      .drawImage(image, { x: 0, y: 0, width: 620, height: 877 });
  }
  header();
  for (const block of [
    "Doctor · " + d.doctor + " · " + (d.specialty ?? ""),
    "Registration · " + d.authority + " · " + d.registration,
    "Patient · " + d.patient,
    "Visit · " + d.date,
    "Diagnosis · " + d.diagnosis,
    ...d.medications.map((m, i) =>
      [
        i + 1 + ". " + m.name,
        "Dose · " + m.dose,
        "Frequency · " + m.frequency,
        "Duration · " + m.duration,
      ].join("\n"),
    ),
    "Instructions · " + (d.instructions || "—"),
    "Follow-up · " + (d.followUp || "—"),
  ]) {
    for (const line of block.split("\n")) {
      let row = "";
      for (const char of line) {
        if (c.measureText(row + char).width > 1060) {
          c.fillText(row, 80, y);
          row = "";
          y += 43;
          if (y > 1590) {
            await add();
            header();
          }
        }
        row += char;
      }
      c.fillText(row, 80, y);
      y += 43;
      if (y > 1590) {
        await add();
        header();
      }
    }
    y += 15;
  }
  await add();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([new Uint8Array(await pdf.save())], { type: "application/pdf" }),
  );
  a.download = "med-predict-demo.pdf";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
