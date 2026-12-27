import nodemailer from "nodemailer";
import { isSmtpConfigured } from "./otp";

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export async function sendPrescriptionPdfEmail(params: {
  to: string;
  recipientName: string;
  doctorName: string;
  serial: string;
  reference: string;
  contentHash?: string;
  issuedAt: Date;
  verifyUrl: string;
  pdfBuffer: Buffer;
  filename: string;
}): Promise<void> {
  if (!isSmtpConfigured()) {
    throw new Error(
      "SMTP email is not configured. Set SMTP_USER and SMTP_PASS in frontend/.env.",
    );
  }

  const host = process.env.SMTP_HOST || "smtp.gmail.com";
  const port = Number(process.env.SMTP_PORT || "465");
  const transporter = nodemailer.createTransport({
    host,
    port,
    secure: port === 465,
    auth: {
      user: process.env.SMTP_USER,
      pass: (process.env.SMTP_PASS || "").replace(/\s+/g, ""),
    },
  });

  const from =
    process.env.SMTP_FROM || `Med-Predict <${process.env.SMTP_USER}>`;
  const issuedStr = new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZoneName: "short",
  }).format(params.issuedAt);

  const safeName = escapeHtml(params.recipientName);
  const safeDoctor = escapeHtml(params.doctorName);
  const safeSerial = escapeHtml(params.serial);
  const safeRef = escapeHtml(params.reference);
  const safeVerifyUrl = escapeHtml(params.verifyUrl);
  const safeHash = params.contentHash
    ? escapeHtml(params.contentHash)
    : "";

  await transporter.sendMail({
    from,
    to: params.to,
    subject: `Your Med-Predict Prescription (${params.serial})`,
    text: [
      `Med-Predict`,
      ``,
      `Hello ${params.recipientName},`,
      ``,
      `Your signed prescription PDF from ${params.doctorName} is attached to this email.`,
      ``,
      `Serial: ${params.serial}`,
      `Reference: ${params.reference}`,
      `Issued: ${issuedStr}`,
      params.contentHash ? `SHA-256: ${params.contentHash}` : "",
      ``,
      `Verify authenticity online:`,
      params.verifyUrl,
      ``,
      `Academic demo only - not valid for pharmacy dispensing.`,
    ]
      .filter(Boolean)
      .join("\n"),
    html: `
      <div style="margin:0;padding:24px;background:#f4f7fc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#0f2544;">
        <div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #dce5f7;border-radius:16px;overflow:hidden;">
          <div style="padding:20px 24px;background:#1246c8;color:#ffffff;">
            <p style="margin:0;font-size:12px;letter-spacing:0.12em;text-transform:uppercase;opacity:0.85;">Med-Predict</p>
            <h1 style="margin:6px 0 0;font-size:20px;font-weight:700;">Your Prescription PDF is Ready</h1>
          </div>
          <div style="padding:24px;line-height:1.55;font-size:14px;">
            <p style="margin:0 0 12px;">Hello <strong>${safeName}</strong>,</p>
            <p style="margin:0 0 16px;color:#334155;">
              Your signed prescription PDF issued by <strong>${safeDoctor}</strong> is attached to this email. You can also scan the embedded QR code or verify the digital fingerprint anytime.
            </p>
            <div style="background:#f8faff;border:1px solid #dce5f7;border-radius:12px;padding:14px 16px;font-size:13px;margin-bottom:18px;">
              <p style="margin:0 0 4px;"><strong>Serial:</strong> <span style="font-family:monospace;">${safeSerial}</span></p>
              <p style="margin:0 0 4px;"><strong>Reference:</strong> <span style="font-family:monospace;">${safeRef}</span></p>
              <p style="margin:0 0 4px;"><strong>Issued:</strong> ${escapeHtml(issuedStr)}</p>
              ${
                safeHash
                  ? `<p style="margin:6px 0 0;font-size:11px;color:#065f46;word-break:break-all;font-family:monospace;">SHA-256: ${safeHash}</p>`
                  : ""
              }
            </div>
            <p style="margin:0 0 20px;">
              <a href="${safeVerifyUrl}" style="display:inline-block;padding:11px 20px;border-radius:10px;background:#1246c8;color:#ffffff;font-weight:600;text-decoration:none;font-size:13px;">
                Verify Prescription Online
              </a>
            </p>
            <p style="margin:0;padding:10px 12px;border-radius:8px;background:#fff7ed;border:1px solid #fed7aa;color:#9a3412;font-size:12px;">
              Demo only · Generated for academic showcase and not valid for pharmacy dispensing.
            </p>
          </div>
        </div>
      </div>
    `,
    attachments: [
      {
        filename: params.filename,
        content: params.pdfBuffer,
        contentType: "application/pdf",
      },
    ],
  });
}

export async function sendSymptomReportPdfEmail(params: {
  to: string;
  patientName: string;
  shortRef: string;
  topCondition: string;
  severity: string;
  createdAt: Date;
  pdfBuffer: Buffer;
  filename: string;
  isEmergency: boolean;
}): Promise<void> {
  if (!isSmtpConfigured()) {
    throw new Error(
      "SMTP email is not configured. Set SMTP_USER and SMTP_PASS in frontend/.env.",
    );
  }

  const host = process.env.SMTP_HOST || "smtp.gmail.com";
  const port = Number(process.env.SMTP_PORT || "465");
  const transporter = nodemailer.createTransport({
    host,
    port,
    secure: port === 465,
    auth: {
      user: process.env.SMTP_USER,
      pass: (process.env.SMTP_PASS || "").replace(/\s+/g, ""),
    },
  });

  const from =
    process.env.SMTP_FROM || `Med-Predict <${process.env.SMTP_USER}>`;
  const createdStr = new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZoneName: "short",
  }).format(params.createdAt);

  const safeName = escapeHtml(params.patientName);
  const safeRef = escapeHtml(params.shortRef);
  const safeCond = escapeHtml(params.topCondition);
  const safeSeverity = escapeHtml(params.severity);

  await transporter.sendMail({
    from,
    to: params.to,
    subject: `Med-Predict Symptom Report (${params.shortRef})`,
    text: [
      "Med-Predict",
      "",
      `Hello ${params.patientName},`,
      "",
      "Your symptom check report PDF is attached to this email.",
      `Report ID: ${params.shortRef}`,
      `Top estimate: ${params.topCondition} (${params.severity})`,
      `Recorded: ${createdStr}`,
      "",
      "For informational use only; always consult a licensed doctor for medical advice.",
    ].join("\n"),
    html: `
      <div style="margin:0;padding:24px;background:#f4f7fc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#0f2544;">
        <div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #dce5f7;border-radius:16px;overflow:hidden;">
          <div style="padding:20px 24px;background:${params.isEmergency ? "#b91c1c" : "#1246c8"};color:#ffffff;">
            <p style="margin:0;font-size:12px;letter-spacing:0.12em;text-transform:uppercase;opacity:0.85;">Med-Predict</p>
            <h1 style="margin:6px 0 0;font-size:20px;font-weight:700;">Symptom Check Report PDF</h1>
          </div>
          <div style="padding:24px;line-height:1.55;font-size:14px;">
            <p style="margin:0 0 12px;">Hello <strong>${safeName}</strong>,</p>
            <p style="margin:0 0 16px;color:#334155;">
              Your symptom check report PDF is attached for your records or to share with a doctor.
            </p>
            <div style="background:#f8faff;border:1px solid #dce5f7;border-radius:12px;padding:14px 16px;font-size:13px;margin-bottom:18px;">
              <p style="margin:0 0 4px;"><strong>Report ID:</strong> <span style="font-family:monospace;">${safeRef}</span></p>
              <p style="margin:0 0 4px;"><strong>Top estimate:</strong> ${safeCond}</p>
              <p style="margin:0 0 4px;"><strong>Severity:</strong> <span style="text-transform:capitalize;">${safeSeverity}</span></p>
              <p style="margin:0;"><strong>Recorded:</strong> ${escapeHtml(createdStr)}</p>
            </div>
            <p style="margin:0;padding:10px 12px;border-radius:8px;background:#fff7ed;border:1px solid #fed7aa;color:#9a3412;font-size:12px;">
              For informational use only; this report is not a medical diagnosis. Always consult a licensed doctor.
            </p>
          </div>
        </div>
      </div>
    `,
    attachments: [
      {
        filename: params.filename,
        content: params.pdfBuffer,
        contentType: "application/pdf",
      },
    ],
  });
}
