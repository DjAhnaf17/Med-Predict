import { z } from "zod";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import { checkRateLimit } from "@/lib/rate-limit";

const schema = z.object({
  pending: z.string().max(80).nullish(),
  message: z.string().trim().max(600).default(""),
  symptoms: z.array(z.string().trim().min(1).max(80)).max(30),
  notes: z.string().max(1000),
  severity: z.enum(["routine", "mild", "moderate", "urgent"]),
  attempts: z.number().int().min(0).max(10),
  confirm: z.boolean(),
});

export async function POST(request: Request) {
  const user = await getCurrentUser();
  if (!user) return Response.json({error: "Sign in to continue."}, {status: 401});
  if (!checkRateLimit(`agents:${user.id}`, 30, 60000).allowed)
    return Response.json({error: "Please wait before trying again."}, {status: 429});
  const parsed = schema.safeParse(await request.json().catch(() => null));
  if (!parsed.success) return Response.json({error: parsed.error.issues[0].message}, {status: 400});
  const {severity, ...input} = parsed.data;
  const backend = process.env.BACKEND_API_URL || "http://127.0.0.1:8000";
  const response = await fetch(`${backend}/agents/stream`, {
    method: "POST", cache: "no-store", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({...input, urgent: severity === "urgent"}),
    signal: AbortSignal.any([request.signal, AbortSignal.timeout(120000)]),
  }).catch(() => null);
  if (!response?.ok || !response.body)
    return Response.json({error: "Agent service unavailable. Check FastAPI."}, {status: 503});

  let buffer = "";
  const stream = response.body.pipeThrough(new TextDecoderStream()).pipeThrough(
    new TransformStream<string, string>({
      async transform(chunk, controller) {
        buffer += chunk;
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (!line) continue;
          const event = JSON.parse(line);
          const urgent = event.status === "urgent";
          if (input.confirm && (urgent || event.status === "complete")) {
            const predictions = urgent ? [] : event.result.scores;
            const saved = await prisma.symptomCheck.create({data: {
              userId: user.id, symptoms: JSON.stringify(event.symptoms),
              severity: urgent ? "urgent" : severity, notes: input.notes,
              topCondition: urgent ? "Emergency Warning" : predictions[0].disease,
              predictions: JSON.stringify(predictions), isEmergency: urgent,
              emergencyReason: urgent ? event.reply : null,
            }}).catch(() => null);
            if (saved) {
              const {id, createdAt, topCondition, isEmergency, emergencyReason} = saved;
              event.check = {id, createdAt, topCondition, isEmergency, emergencyReason,
                severity: saved.severity, symptoms: event.symptoms, notes: input.notes, predictions};
            } else event.saveError = true;
          }
          controller.enqueue(JSON.stringify(event) + "\n");
        }
      },
    })
  ).pipeThrough(new TextEncoderStream());
  return new Response(stream, {headers: {"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"}});
}
