import { createHmac, timingSafeEqual } from "node:crypto";

export interface WhatsAppDeliveryInput {
  toPhone: string;
  recipientName: string;
  reference: string;
  serial: string;
  verifyUrl: string;
}

export interface WhatsAppDeliveryResult {
  sent: boolean;
  mode: "meta_cloud_api" | "wa_me_fallback";
  messageId?: string;
  shareUrl: string;
  notice: string;
}

export function normalizePhoneE164Digits(raw: string): string | null {
  const digits = raw.replace(/\D/g, "");
  // Default 10-digit Indian mobile numbers to country code 91 for Chennai demo convenience.
  if (digits.length === 10) return `91${digits}`;
  if (digits.length >= 11 && digits.length <= 15) return digits;
  return null;
}

/**
 * Privacy-safe WhatsApp alert message: never includes diagnoses or medication lists.
 */
export function buildSafeWhatsAppMessage(input: {
  recipientName: string;
  serial: string;
  reference: string;
  verifyUrl: string;
}): string {
  const firstName = input.recipientName.trim().split(/\s+/)[0] || "Patient";
  return [
    `Hello ${firstName},`,
    `Your Med-Predict prescription record (${input.serial}) is ready.`,
    `Verify authenticity (Ref ${input.reference}):`,
    input.verifyUrl,
    `For your privacy, medical details stay inside your Med-Predict account. (Demo platform)`,
  ].join("\n");
}

export function buildWaMeUrl(digits: string, text: string): string {
  return `https://wa.me/${digits}?text=${encodeURIComponent(text)}`;
}

export function isMetaWhatsAppConfigured(): boolean {
  return Boolean(
    process.env.WHATSAPP_PHONE_NUMBER_ID?.trim() &&
      process.env.WHATSAPP_ACCESS_TOKEN?.trim(),
  );
}

export async function sendPrescriptionWhatsApp(
  input: WhatsAppDeliveryInput,
): Promise<WhatsAppDeliveryResult> {
  const digits = normalizePhoneE164Digits(input.toPhone);
  if (!digits) {
    throw new Error("Enter a valid phone number with country code (e.g. +91 98765 43210).");
  }

  const safeText = buildSafeWhatsAppMessage({
    recipientName: input.recipientName,
    serial: input.serial,
    reference: input.reference,
    verifyUrl: input.verifyUrl,
  });
  const shareUrl = buildWaMeUrl(digits, safeText);

  const phoneNumberId = process.env.WHATSAPP_PHONE_NUMBER_ID?.trim();
  const token = process.env.WHATSAPP_ACCESS_TOKEN?.trim();
  const apiVersion = process.env.WHATSAPP_API_VERSION?.trim() || "v22.0";

  if (!phoneNumberId || !token) {
    return {
      sent: false,
      mode: "wa_me_fallback",
      shareUrl,
      notice:
        "Meta WhatsApp Cloud API keys are not set yet. Open the secure WhatsApp link below to send manually (zero-cost fallback).",
    };
  }

  const res = await fetch(
    `https://graph.facebook.com/${apiVersion}/${encodeURIComponent(phoneNumberId)}/messages`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        messaging_product: "whatsapp",
        recipient_type: "individual",
        to: digits,
        type: "text",
        text: {
          preview_url: true,
          body: safeText,
        },
      }),
      cache: "no-store",
    },
  );

  const json = (await res.json().catch(() => null)) as {
    messages?: { id?: string }[];
    error?: { message?: string };
  } | null;

  if (!res.ok) {
    return {
      sent: false,
      mode: "wa_me_fallback",
      shareUrl,
      notice:
        json?.error?.message
          ? `Meta API returned an error (${json.error.message}). Use the direct WhatsApp link instead.`
          : "Meta API delivery failed. Use the direct WhatsApp link instead.",
    };
  }

  return {
    sent: true,
    mode: "meta_cloud_api",
    messageId: json?.messages?.[0]?.id,
    shareUrl,
    notice: "Privacy-safe WhatsApp alert sent via Meta WhatsApp Cloud API.",
  };
}

export function verifyMetaWebhookSignature(
  rawBody: string,
  signatureHeader: string | null,
): boolean {
  const secret = process.env.WHATSAPP_APP_SECRET?.trim();
  if (!secret || !signatureHeader || !signatureHeader.startsWith("sha256=")) {
    return false;
  }
  const received = signatureHeader.slice("sha256=".length);
  const expected = createHmac("sha256", secret).update(rawBody).digest("hex");
  if (!/^[0-9a-f]+$/i.test(received) || received.length !== expected.length) {
    return false;
  }
  return timingSafeEqual(
    Buffer.from(received, "hex"),
    Buffer.from(expected, "hex"),
  );
}
