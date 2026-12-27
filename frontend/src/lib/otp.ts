import crypto from "crypto";
import nodemailer from "nodemailer";

export const OTP_TTL_MINUTES = 5;
export const ACTIVATION_OTP_TTL_MINUTES = 10;
export const OTP_MAX_ATTEMPTS = 5;
export const OTP_RESEND_COOLDOWN_SECONDS = 30;

export type OtpPurpose = "LOGIN" | "VERIFY_EMAIL";

export function generateOtpCode(): string {
  return String(crypto.randomInt(100000, 1000000));
}

export function hashOtpCode(email: string, code: string): string {
  return crypto
    .createHash("sha256")
    .update(`${email.toLowerCase().trim()}:${code.trim()}`)
    .digest("hex");
}

export function safeEqualHex(a: string, b: string): boolean {
  const bufA = Buffer.from(a, "hex");
  const bufB = Buffer.from(b, "hex");
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

export function maskEmail(email: string): string {
  const [local, domain] = email.split("@");
  if (!local || !domain) return email;
  if (local.length <= 2) return `${local[0] ?? "*"}***@${domain}`;
  return `${local.slice(0, 2)}${"*".repeat(Math.min(4, local.length - 2))}@${domain}`;
}

export function isSmtpConfigured(): boolean {
  return Boolean(process.env.SMTP_USER && process.env.SMTP_PASS);
}

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export async function sendLoginOtpEmail(params: {
  to: string;
  fullName: string;
  code: string;
  purpose?: OtpPurpose;
}): Promise<{ deliveredVia: "smtp" | "dev_console"; devPreviewOtp?: string }> {
  const { to, fullName, code, purpose = "LOGIN" } = params;
  const isActivation = purpose === "VERIFY_EMAIL";
  const ttlMinutes = isActivation
    ? ACTIVATION_OTP_TTL_MINUTES
    : OTP_TTL_MINUTES;

  if (isSmtpConfigured()) {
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
    const requestedAt = new Intl.DateTimeFormat("en-GB", {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      timeZoneName: "short",
    }).format(new Date());
    const safeName = escapeHtml(fullName);
    const safeEmail = escapeHtml(to);

    const subject = isActivation
      ? `Activate your Med-Predict account: ${code}`
      : `Med-Predict verification code: ${code}`;
    const heading = isActivation
      ? "Activate your account"
      : "Confirm your sign-in";
    const intro = isActivation
      ? `Hi ${safeName}, welcome to Med-Predict. Enter the activation code below on the login page to verify your email and activate your account.`
      : `Hi ${safeName}, enter the verification code below to sign in to your Med-Predict account.`;
    const preheader = isActivation
      ? `Your Med-Predict account activation code expires in ${ttlMinutes} minutes.`
      : `Your Med-Predict verification code expires in ${ttlMinutes} minutes. Do not share it with anyone.`;

    await transporter.sendMail({
      from,
      to,
      subject,
      text: [
        `Med-Predict`,
        `${isActivation ? "Activation code" : "Verification code"}: ${code}`,
        "",
        `Hi ${fullName},`,
        "",
        isActivation
          ? `Welcome to Med-Predict. Enter this code on the login page to verify ${to} and activate your account.`
          : `Use this code to complete your sign-in to Med-Predict (${to}).`,
        `This code expires in ${ttlMinutes} minutes and can only be used once.`,
        "",
        `Requested: ${requestedAt}`,
        "",
        `For your security, do not share this code with anyone. Med-Predict will never ask for it over phone, message, or email.`,
        isActivation
          ? `If you did not create this account, you can safely ignore this email.`
          : `If you did not request this sign-in, please ignore this email and change your password.`,
        "",
        `—`,
        `Med-Predict Security`,
        `This is an automated message. Please do not reply.`,
      ].join("\n"),
      html: `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(subject)}</title>
</head>
<body style="margin:0;padding:0;background-color:#f4f6f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;color:#111827;">
  <div style="display:none;max-height:0;overflow:hidden;opacity:0;">
    ${preheader}
  </div>
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#f4f6f9;padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:520px;background-color:#ffffff;border:1px solid #e5e7eb;border-radius:12px;overflow:hidden;">
          <tr>
            <td style="padding:24px 32px;border-bottom:1px solid #f0f2f5;">
              <table role="presentation" cellspacing="0" cellpadding="0">
                <tr>
                  <td style="width:28px;height:28px;background-color:#1246c8;border-radius:7px;text-align:center;vertical-align:middle;color:#ffffff;font-size:16px;font-weight:700;line-height:28px;">+</td>
                  <td style="padding-left:10px;font-size:17px;font-weight:700;color:#0f2544;letter-spacing:-0.01em;">Med-<span style="color:#1246c8;">Predict</span></td>
                </tr>
              </table>
            </td>
          </tr>
          <tr>
            <td style="padding:32px;">
              <h1 style="margin:0 0 12px;font-size:20px;font-weight:600;color:#111827;letter-spacing:-0.01em;">
                ${heading}
              </h1>
              <p style="margin:0 0 24px;font-size:14px;line-height:1.6;color:#4b5563;">
                ${intro}
              </p>
              <div style="background-color:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:20px;text-align:center;margin-bottom:24px;">
                <div style="font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:32px;font-weight:700;letter-spacing:10px;color:#0f2544;font-variant-numeric:tabular-nums;padding-left:10px;">
                  ${code}
                </div>
                <p style="margin:10px 0 0;font-size:12px;color:#6b7280;">
                  Valid for ${ttlMinutes} minutes &middot; Single use
                </p>
              </div>
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="border-top:1px solid #f0f2f5;border-bottom:1px solid #f0f2f5;margin-bottom:22px;">
                <tr>
                  <td style="padding:10px 0;font-size:12px;color:#6b7280;">Account</td>
                  <td align="right" style="padding:10px 0;font-size:12px;color:#111827;font-weight:500;">${safeEmail}</td>
                </tr>
                <tr>
                  <td style="padding:0 0 10px;font-size:12px;color:#6b7280;">Requested</td>
                  <td align="right" style="padding:0 0 10px;font-size:12px;color:#111827;font-weight:500;">${requestedAt}</td>
                </tr>
              </table>
              <p style="margin:0 0 12px;font-size:12.5px;line-height:1.6;color:#4b5563;">
                Never share this code with anyone. Med-Predict will not ask for it by phone, message, or email.
              </p>
              <p style="margin:0;font-size:12.5px;line-height:1.6;color:#6b7280;">
                ${isActivation ? "If you didn&rsquo;t create a Med-Predict account, you can safely ignore this email." : "If you didn&rsquo;t attempt to sign in, you can safely ignore this email&mdash;consider changing your password if you suspect unauthorized access."}
              </p>
            </td>
          </tr>
          <tr>
            <td style="padding:18px 32px;background-color:#f9fafb;border-top:1px solid #f0f2f5;">
              <p style="margin:0;font-size:11px;line-height:1.5;color:#9ca3af;text-align:center;">
                Automated security email from Med-Predict &middot; Do not reply<br />
                For informational use only; consult a licensed doctor for medical advice.
              </p>
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>`,
    });

    return { deliveredVia: "smtp" };
  }

  console.log(
    `\n[Med-Predict OTP:${purpose}] Code for ${to}: ${code} (expires in ${ttlMinutes}m)\n`
  );
  return {
    deliveredVia: "dev_console",
    devPreviewOtp: process.env.NODE_ENV !== "production" ? code : undefined,
  };
}
