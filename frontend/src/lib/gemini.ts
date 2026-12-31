const DEFAULT_GEMINI_MODEL = "gemini-2.5-flash";

export function getGeminiApiKey(): string | null {
  const key =
    process.env.GEMINI_API_KEY?.trim() ||
    process.env.GOOGLE_API_KEY?.trim() ||
    "";
  return key || null;
}

export function getGeminiModel(): string {
  return process.env.MODEL_FAST?.trim() || DEFAULT_GEMINI_MODEL;
}

/**
 * Strip direct contact identifiers before sending free-text snippets to an LLM API.
 */
export function redactPii(text: string): string {
  return text
    .replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi, "[EMAIL]")
    .replace(/https?:\/\/\S+/gi, "[URL]")
    .replace(/(?:\+?\d[\d\s\-()]{8,}\d)/g, "[PHONE]")
    .replace(/\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b/g, "[ID]")
    .trim();
}

export type GeminiPart =
  | { text: string }
  | { inline_data: { mime_type: string; data: string } };

export async function callGeminiJson<T>(options: {
  parts: GeminiPart[];
  systemInstruction: string;
  temperature?: number;
  maxOutputTokens?: number;
  signal?: AbortSignal;
  model?: string;
}): Promise<T> {
  const apiKey = getGeminiApiKey();
  if (!apiKey) {
    throw new Error(
      "Gemini API key is missing. Add GEMINI_API_KEY or GOOGLE_API_KEY in frontend/.env.",
    );
  }

  const model = options.model ?? getGeminiModel();
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;

  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      system_instruction: {
        parts: [{ text: options.systemInstruction }],
      },
      contents: [{ role: "user", parts: options.parts }],
      generationConfig: {
        temperature: options.temperature ?? 0.2,
        maxOutputTokens: options.maxOutputTokens ?? 2048,
        responseMimeType: "application/json",
      },
    }),
    cache: "no-store",
    signal: options.signal,
  });

  const payload = (await res.json().catch(() => null)) as {
    candidates?: { content?: { parts?: { text?: string }[] } }[];
    error?: { message?: string };
  } | null;

  if (!res.ok) {
    throw new Error(
      payload?.error?.message || `Gemini request failed (${res.status}).`,
    );
  }

  const rawText = payload?.candidates?.[0]?.content?.parts
    ?.map((p) => p.text ?? "")
    .join("")
    .trim();

  if (!rawText) {
    throw new Error("Gemini returned an empty response. Please try again.");
  }

  const cleaned = rawText
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  try {
    return JSON.parse(cleaned) as T;
  } catch {
    throw new Error("Could not parse structured AI response. Please retry.");
  }
}
