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
  let y = 0;
  function header() {
    c.fillStyle = "white";
    c.fillRect(0, 0, 1240, 1754);
    c.fillStyle = "#1246c8";
    c.font = "bold 43px sans-serif";
    c.fillText("Med-Predict", 80, 96);
    c.fillStyle = "#9a3412";
    c.font = "bold 26px sans-serif";
    c.fillText("DEMO ONLY · NOT VALID FOR DISPENSING", 80, 153);
    c.fillStyle = "#0f2544";
    c.font = "25px sans-serif";
    c.fillText("Approved " + new Date(rx.approvedAt).toISOString(), 80, 209);
    c.fillText("Verify reference · " + rx.code.slice(-12), 80, 254);
    c.drawImage(qr, 932, 52);
    y = 345;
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
