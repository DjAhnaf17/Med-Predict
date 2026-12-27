import crypto from "crypto";
import nodemailer from "nodemailer";

export const OTP_TTL_MINUTES = 5;
export const OTP_MAX_ATTEMPTS = 5;
export const OTP_RESEND_COOLDOWN_SECONDS = 30;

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
}): Promise<{ deliveredVia: "smtp" | "dev_console"; devPreviewOtp?: string }> {
  const { to, fullName, code } = params;

  if (isSmtpConfigured()) {
    const host = process.env.SMTP_HOST || "smtp.gmail.com";
    const port = Number(process.env.SMTP_PORT || "465");
    const transporter = nodemailer.createTransport({
      host,
      port,
      secure: port === 465,
      auth: {
        user: process.env.SMTP_USER,
        pass: process.env.SMTP_PASS,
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

    await transporter.sendMail({
      from,
      to,
      subject: `${code} is your Med-Predict sign-in code (Do Not Share)`,
      text: [
        `Hi ${fullName},`,
        "",
        `Your 6-digit Med-Predict verification code is: ${code}`,
        "",
        `Requested: ${requestedAt}`,
        `Valid for: ${OTP_TTL_MINUTES} minutes (single use only)`,
        "",
        "SECURITY NOTICE — PLEASE READ:",
        "- NEVER share this code with anyone, including anyone claiming to be Med-Predict support or staff.",
        "- Med-Predict will never ask for this code by phone, SMS, WhatsApp, or email reply.",
        "- Only enter this code on the official Med-Predict sign-in page you opened yourself.",
        "- If you did NOT try to sign in, someone may know your password. Please ignore this code and change your password immediately.",
        "",
        "This is an automated security email. Please do not reply.",
        "Med-Predict — For informational use only; always consult a licensed doctor for medical advice.",
      ].join("\n"),
      html: `
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 520px; margin: 0 auto; padding: 28px; background: #eef3fd; border-radius: 16px;">
          <div style="background: #ffffff; padding: 28px; border-radius: 14px; border: 1px solid #dce5f7; box-shadow: 0 8px 24px -12px rgba(18,52,130,0.16);">
            <div style="margin-bottom: 18px;">
              <h2 style="margin: 0; color: #1246c8; font-size: 20px; font-weight: 700;">Med-Predict</h2>
              <p style="margin: 4px 0 0; color: #5a6b84; font-size: 12px;">Account Security Verification</p>
            </div>

            <p style="margin: 0 0 14px; color: #0f2544; font-size: 14px;">
              Hi <strong>${escapeHtml(fullName)}</strong>,
            </p>
            <p style="margin: 0 0 18px; color: #3d4f69; font-size: 13.5px; line-height: 1.55;">
              Use the one-time verification code below to finish signing in to your account:
            </p>

            <div style="background: #eff4ff; border: 1.5px solid #bfd2f7; border-radius: 12px; padding: 18px; text-align: center; font-size: 32px; font-weight: 700; letter-spacing: 8px; color: #0f2544; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;">
              ${code}
            </div>

            <p style="margin: 12px 0 20px; text-align: center; color: #5a6b84; font-size: 12px;">
              Expires in <strong>${OTP_TTL_MINUTES} minutes</strong> &middot; Single use only &middot; ${requestedAt}
            </p>

            <div style="background: #fef6e7; border: 1px solid #f4d38a; border-radius: 10px; padding: 14px 16px; margin-bottom: 16px;">
              <p style="margin: 0 0 8px; color: #8a5600; font-size: 12px; font-weight: 700;">
                &#9888;&#65039; Important Security Precautions
              </p>
              <ul style="margin: 0; padding-left: 18px; color: #6e4600; font-size: 12px; line-height: 1.6;">
                <li><strong>Never share this code</strong> with anyone—not even someone claiming to be support, a doctor, or an admin.</li>
                <li>We will <strong>never</strong> ask for your OTP by phone call, SMS, WhatsApp, or email reply.</li>
                <li>Only type this code directly into the Med-Predict sign-in page you opened yourself.</li>
                <li>Keep your patient account private—always log out on shared or public devices.</li>
              </ul>
            </div>

            <div style="background: #fef1ee; border: 1px solid #f2b5a8; border-radius: 10px; padding: 12px 14px;">
              <p style="margin: 0; color: #a63421; font-size: 12px; line-height: 1.55;">
                <strong>Didn&rsquo;t request this code?</strong> Someone else may have tried to sign in using your email and password. Do <strong>not</strong> share this code, and change your password immediately to keep your account safe.
              </p>
            </div>

            <hr style="border: none; border-top: 1px solid #e6ecf8; margin: 20px 0 14px;" />
            <p style="margin: 0; color: #7386a3; font-size: 11px; line-height: 1.5; text-align: center;">
              This is an automated security message—please do not reply.<br />
              Med-Predict &middot; For informational use only; always consult a doctor for medical advice.
            </p>
          </div>
        </div>
      `,
    });

    return { deliveredVia: "smtp" };
  }

  // Zero-setup local development fallback when SMTP_USER/SMTP_PASS are unset
  if (process.env.NODE_ENV === "production") throw new Error("SMTP is required");
  console.log(`\n[Med-Predict OTP] Verification code for ${to}: ${code} (expires in ${OTP_TTL_MINUTES}m)\n`);
  return {
    deliveredVia: "dev_console",
    devPreviewOtp: code,
  };
}
