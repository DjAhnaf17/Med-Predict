import crypto from "crypto";
import fs from "fs";
import path from "path";
import nodemailer from "nodemailer";

export const OTP_TTL_MINUTES = 5;
export const ACTIVATION_OTP_TTL_MINUTES = 10;
export const ACTIVATION_LINK_TTL_HOURS = 24;
export const PASSWORD_RESET_TTL_MINUTES = 30;
export const OTP_MAX_ATTEMPTS = 5;
export const OTP_RESEND_COOLDOWN_SECONDS = 30;

export type OtpPurpose = "LOGIN" | "VERIFY_EMAIL" | "PASSWORD_RESET";

export const LOGO_CID = "medpredict-logo";

export function generateOtpCode(): string {
  return String(crypto.randomInt(100000, 1000000));
}

export function hashOtpCode(email: string, code: string): string {
  return crypto
    .createHash("sha256")
    .update(`${email.toLowerCase().trim()}:${code.trim()}`)
    .digest("hex");
}

export function generateActivationToken(): string {
  return crypto.randomBytes(32).toString("base64url");
}

export function hashActivationToken(email: string, token: string): string {
  return crypto
    .createHash("sha256")
    .update(`activate-v1:${email.toLowerCase().trim()}:${token.trim()}`)
    .digest("hex");
}

export function hashPasswordResetToken(email: string, token: string): string {
  return crypto
    .createHash("sha256")
    .update(`reset-v1:${email.toLowerCase().trim()}:${token.trim()}`)
    .digest("hex");
}

export function safeEqualHex(a: string, b: string): boolean {
  if (!/^[0-9a-f]+$/i.test(a) || !/^[0-9a-f]+$/i.test(b)) return false;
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

export function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function getSafeAppOrigin(requestUrl?: string): string {
  const configured =
    process.env.NEXT_PUBLIC_APP_URL?.trim() || process.env.APP_URL?.trim();
  if (configured && /^https?:\/\//i.test(configured)) {
    return configured.replace(/\/$/, "");
  }
  if (requestUrl) {
    try {
      const parsed = new URL(requestUrl);
      if (parsed.protocol === "https:" || parsed.protocol === "http:") {
        return parsed.origin;
      }
    } catch {
      // Fallback below
    }
  }
  return "https://med-predict.vercel.app";
}

export function getLogoAttachment() {
  try {
    const logoPath = path.join(process.cwd(), "public", "med-predict-logo.jpg");
    if (fs.existsSync(logoPath)) {
      return {
        filename: "med-predict-logo.jpg",
        content: fs.readFileSync(logoPath),
        cid: LOGO_CID,
        contentType: "image/jpeg",
      };
    }
  } catch {
    // Continue cleanly without inline logo if filesystem access fails
  }
  return null;
}

function createTransporter() {
  const host = process.env.SMTP_HOST || "smtp.gmail.com";
  const port = Number(process.env.SMTP_PORT || "465");
  return nodemailer.createTransport({
    host,
    port,
    secure: port === 465,
    auth: {
      user: process.env.SMTP_USER,
      pass: (process.env.SMTP_PASS || "").replace(/\s+/g, ""),
    },
  });
}

function emailHeaderHtml(hasLogo: boolean): string {
  return `<tr>
    <td style="padding:22px 32px;border-bottom:1px solid #e5e7eb;">
      <table role="presentation" cellspacing="0" cellpadding="0">
        <tr>
          ${
            hasLogo
              ? `<td style="vertical-align:middle;"><img src="cid:${LOGO_CID}" alt="Med-Predict" width="32" height="32" style="display:block;width:32px;height:32px;border-radius:8px;object-fit:cover;border:1px solid #e2e8f0;" /></td>`
              : `<td style="width:30px;height:30px;background-color:#1246c8;border-radius:8px;text-align:center;vertical-align:middle;color:#ffffff;font-size:17px;font-weight:700;line-height:30px;">+</td>`
          }
          <td style="padding-left:10px;vertical-align:middle;font-size:17px;font-weight:700;color:#0f2544;letter-spacing:-0.01em;">
            Med-Predict
          </td>
        </tr>
      </table>
    </td>
  </tr>`;
}

export async function sendAccountActivationEmail(params: {
  to: string;
  fullName: string;
  activationUrl: string;
}): Promise<{ deliveredVia: "smtp" | "dev_console"; devPreviewUrl?: string }> {
  const { to, fullName, activationUrl } = params;

  if (isSmtpConfigured()) {
    const transporter = createTransporter();
    const logo = getLogoAttachment();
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
    const safeUrl = escapeHtml(activationUrl);

    await transporter.sendMail({
      from,
      to,
      subject: "Activate your Med-Predict account",
      attachments: logo ? [logo] : undefined,
      text: [
        "Med-Predict",
        "",
        `Hi ${fullName},`,
        "",
        "Thanks for registering. Click the link below to verify your email address and activate your Med-Predict account:",
        activationUrl,
        "",
        `This link expires in ${ACTIVATION_LINK_TTL_HOURS} hours and can only be used once.`,
        `Account: ${to}`,
        `Requested: ${requestedAt}`,
        "",
        "If you did not create this account, you can safely ignore this email.",
        "",
        "Med-Predict",
      ].join("\n"),
      html: `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Activate your Med-Predict account</title>
</head>
<body style="margin:0;padding:0;background-color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;color:#0f172a;">
  <div style="display:none;max-height:0;overflow:hidden;opacity:0;">
    Confirm your email address to activate your Med-Predict account. Link valid for ${ACTIVATION_LINK_TTL_HOURS} hours.
  </div>
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#f8fafc;padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:520px;background-color:#ffffff;border:1px solid #e2e8f0;border-radius:12px;overflow:hidden;">
          ${emailHeaderHtml(Boolean(logo))}
          <tr>
            <td style="padding:32px;">
              <h1 style="margin:0 0 12px;font-size:20px;font-weight:600;color:#0f2544;letter-spacing:-0.01em;">
                Activate your account
              </h1>
              <p style="margin:0 0 22px;font-size:14px;line-height:1.6;color:#475569;">
                Hi ${safeName}, thanks for signing up for Med-Predict. Click the button below to confirm your email address and activate your account.
              </p>
              <table role="presentation" cellspacing="0" cellpadding="0" style="margin:0 0 24px;">
                <tr>
                  <td style="border-radius:8px;background-color:#1246c8;">
                    <a href="${safeUrl}" target="_blank" rel="noopener noreferrer" style="display:inline-block;padding:12px 24px;font-size:14px;font-weight:600;color:#ffffff;text-decoration:none;border-radius:8px;">
                      Activate account
                    </a>
                  </td>
                </tr>
              </table>
              <p style="margin:0 0 18px;font-size:12.5px;line-height:1.6;color:#64748b;">
                If the button doesn&rsquo;t work, copy and paste this link into your browser:<br />
                <a href="${safeUrl}" style="color:#1246c8;word-break:break-all;">${safeUrl}</a>
              </p>
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="border-top:1px solid #f1f5f9;border-bottom:1px solid #f1f5f9;margin-bottom:18px;">
                <tr>
                  <td style="padding:10px 0;font-size:12px;color:#64748b;">Account</td>
                  <td align="right" style="padding:10px 0;font-size:12px;color:#0f172a;font-weight:500;">${safeEmail}</td>
                </tr>
                <tr>
                  <td style="padding:0 0 10px;font-size:12px;color:#64748b;">Expires</td>
                  <td align="right" style="padding:0 0 10px;font-size:12px;color:#0f172a;font-weight:500;">${ACTIVATION_LINK_TTL_HOURS} hours &middot; Single use</td>
                </tr>
              </table>
              <p style="margin:0;font-size:12.5px;line-height:1.6;color:#64748b;">
                If you didn&rsquo;t create a Med-Predict account, you can safely ignore this email.
              </p>
            </td>
          </tr>
          <tr>
            <td style="padding:18px 32px;background-color:#f8fafc;border-top:1px solid #e2e8f0;">
              <p style="margin:0;font-size:11px;line-height:1.5;color:#94a3b8;text-align:center;">
                Sent by Med-Predict &middot; Automated account email, do not reply.<br />
                For informational use only; always consult a licensed doctor for medical advice.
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
    `\n[Med-Predict ACTIVATE] Link for ${to}: ${activationUrl} (expires in ${ACTIVATION_LINK_TTL_HOURS}h)\n`
  );
  return {
    deliveredVia: "dev_console",
    devPreviewUrl: process.env.NODE_ENV !== "production" ? activationUrl : undefined,
  };
}

export async function sendPasswordResetEmail(params: {
  to: string;
  fullName: string;
  resetUrl: string;
}): Promise<{ deliveredVia: "smtp" | "dev_console"; devPreviewUrl?: string }> {
  const { to, fullName, resetUrl } = params;

  if (isSmtpConfigured()) {
    const transporter = createTransporter();
    const logo = getLogoAttachment();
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
    const safeUrl = escapeHtml(resetUrl);

    await transporter.sendMail({
      from,
      to,
      subject: "Reset your Med-Predict password",
      attachments: logo ? [logo] : undefined,
      text: [
        "Med-Predict",
        "",
        `Hi ${fullName},`,
        "",
        "We received a request to reset your Med-Predict password. Open the link below to choose a new password:",
        resetUrl,
        "",
        `This link expires in ${PASSWORD_RESET_TTL_MINUTES} minutes and can only be used once.`,
        `Account: ${to}`,
        `Requested: ${requestedAt}`,
        "",
        "If you did not request a password reset, you can safely ignore this email—your current password stays unchanged.",
      ].join("\n"),
      html: `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Reset your Med-Predict password</title>
</head>
<body style="margin:0;padding:0;background-color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;color:#0f172a;">
  <div style="display:none;max-height:0;overflow:hidden;opacity:0;">
    Reset your Med-Predict password. Link valid for ${PASSWORD_RESET_TTL_MINUTES} minutes.
  </div>
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#f8fafc;padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:520px;background-color:#ffffff;border:1px solid #e2e8f0;border-radius:12px;overflow:hidden;">
          ${emailHeaderHtml(Boolean(logo))}
          <tr>
            <td style="padding:32px;">
              <h1 style="margin:0 0 12px;font-size:20px;font-weight:600;color:#0f2544;letter-spacing:-0.01em;">
                Reset your password
              </h1>
              <p style="margin:0 0 22px;font-size:14px;line-height:1.6;color:#475569;">
                Hi ${safeName}, click the button below to choose a new password for your Med-Predict account.
              </p>
              <table role="presentation" cellspacing="0" cellpadding="0" style="margin:0 0 24px;">
                <tr>
                  <td style="border-radius:8px;background-color:#1246c8;">
                    <a href="${safeUrl}" target="_blank" rel="noopener noreferrer" style="display:inline-block;padding:12px 24px;font-size:14px;font-weight:600;color:#ffffff;text-decoration:none;border-radius:8px;">
                      Reset password
                    </a>
                  </td>
                </tr>
              </table>
              <p style="margin:0 0 18px;font-size:12.5px;line-height:1.6;color:#64748b;">
                If the button doesn&rsquo;t work, copy and paste this link into your browser:<br />
                <a href="${safeUrl}" style="color:#1246c8;word-break:break-all;">${safeUrl}</a>
              </p>
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="border-top:1px solid #f1f5f9;border-bottom:1px solid #f1f5f9;margin-bottom:18px;">
                <tr>
                  <td style="padding:10px 0;font-size:12px;color:#64748b;">Account</td>
                  <td align="right" style="padding:10px 0;font-size:12px;color:#0f172a;font-weight:500;">${safeEmail}</td>
                </tr>
                <tr>
                  <td style="padding:0 0 10px;font-size:12px;color:#64748b;">Expires</td>
                  <td align="right" style="padding:0 0 10px;font-size:12px;color:#0f172a;font-weight:500;">${PASSWORD_RESET_TTL_MINUTES} minutes &middot; Single use</td>
                </tr>
              </table>
              <p style="margin:0;font-size:12.5px;line-height:1.6;color:#64748b;">
                If you didn&rsquo;t request this reset, you can safely ignore this email. Your existing password remains unchanged.
              </p>
            </td>
          </tr>
          <tr>
            <td style="padding:18px 32px;background-color:#f8fafc;border-top:1px solid #e2e8f0;">
              <p style="margin:0;font-size:11px;line-height:1.5;color:#94a3b8;text-align:center;">
                Sent by Med-Predict &middot; Automated security email, do not reply.<br />
                For informational use only; always consult a licensed doctor for medical advice.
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
    `\n[Med-Predict RESET] Link for ${to}: ${resetUrl} (expires in ${PASSWORD_RESET_TTL_MINUTES}m)\n`
  );
  return {
    deliveredVia: "dev_console",
    devPreviewUrl: process.env.NODE_ENV !== "production" ? resetUrl : undefined,
  };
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
    const transporter = createTransporter();
    const logo = getLogoAttachment();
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
      ? `Verify your Med-Predict email: ${code}`
      : `Med-Predict sign-in code: ${code}`;
    const heading = isActivation ? "Verify your email" : "Confirm your sign-in";
    const intro = isActivation
      ? `Hi ${safeName}, enter the code below to verify your email address.`
      : `Hi ${safeName}, enter the 6-digit code below to finish signing in to your Med-Predict account.`;

    await transporter.sendMail({
      from,
      to,
      subject,
      attachments: logo ? [logo] : undefined,
      text: [
        "Med-Predict",
        `${isActivation ? "Verification code" : "Sign-in code"}: ${code}`,
        "",
        `Hi ${fullName},`,
        "",
        `Enter this code to complete verification for ${to}.`,
        `This code expires in ${ttlMinutes} minutes and can only be used once.`,
        "",
        `Requested: ${requestedAt}`,
        "",
        "Do not share this code with anyone.",
        "If you did not request this, ignore this email and consider updating your password.",
      ].join("\n"),
      html: `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(subject)}</title>
</head>
<body style="margin:0;padding:0;background-color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;color:#0f172a;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color:#f8fafc;padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:520px;background-color:#ffffff;border:1px solid #e2e8f0;border-radius:12px;overflow:hidden;">
          ${emailHeaderHtml(Boolean(logo))}
          <tr>
            <td style="padding:32px;">
              <h1 style="margin:0 0 12px;font-size:20px;font-weight:600;color:#0f2544;letter-spacing:-0.01em;">
                ${heading}
              </h1>
              <p style="margin:0 0 24px;font-size:14px;line-height:1.6;color:#475569;">
                ${intro}
              </p>
              <div style="background-color:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:20px;text-align:center;margin-bottom:24px;">
                <div style="font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:32px;font-weight:700;letter-spacing:10px;color:#0f2544;font-variant-numeric:tabular-nums;padding-left:10px;">
                  ${code}
                </div>
                <p style="margin:10px 0 0;font-size:12px;color:#64748b;">
                  Valid for ${ttlMinutes} minutes &middot; Single use
                </p>
              </div>
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="border-top:1px solid #f1f5f9;border-bottom:1px solid #f1f5f9;margin-bottom:18px;">
                <tr>
                  <td style="padding:10px 0;font-size:12px;color:#64748b;">Account</td>
                  <td align="right" style="padding:10px 0;font-size:12px;color:#0f172a;font-weight:500;">${safeEmail}</td>
                </tr>
                <tr>
                  <td style="padding:0 0 10px;font-size:12px;color:#64748b;">Requested</td>
                  <td align="right" style="padding:0 0 10px;font-size:12px;color:#0f172a;font-weight:500;">${requestedAt}</td>
                </tr>
              </table>
              <p style="margin:0;font-size:12.5px;line-height:1.6;color:#64748b;">
                Never share this code with anyone. If you did not try to sign in, you can ignore this email and change your password if needed.
              </p>
            </td>
          </tr>
          <tr>
            <td style="padding:18px 32px;background-color:#f8fafc;border-top:1px solid #e2e8f0;">
              <p style="margin:0;font-size:11px;line-height:1.5;color:#94a3b8;text-align:center;">
                Sent by Med-Predict &middot; Automated security email, do not reply.<br />
                For informational use only; always consult a licensed doctor for medical advice.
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
