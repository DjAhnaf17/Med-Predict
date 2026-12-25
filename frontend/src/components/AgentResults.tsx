import type { CheckPrediction, SavedSymptomCheck } from "./SymptomCheckPanel";

export interface AgentTurn {
  status: "review" | "follow_up" | "urgent" | "complete" | "abstained";
  reply: string;
  symptoms: string[];
  attempts: number;
  pending?: string | null;
  result?: {
    evidence: { excerpt: string; source: string };
    scores: CheckPrediction[];
    references: { disease: string; distance: number; description: string }[];
  };
  check?: SavedSymptomCheck;
  saveError?: boolean;
}

export async function readTurn(response: Response, progress: (label: string) => void): Promise<AgentTurn> {
  if (!response.ok || !response.body) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || "Unable to start analysis.");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.error) throw new Error(event.error);
      if (event.step) progress(event.label);
      else if (event.status) return event;
    }
  }
  throw new Error("Analysis interrupted. Please try again.");
}

export function AgentResults({turn}: {turn: AgentTurn}) {
  const data = turn.result;
  if (!data) return null;
  return (
    <div className="space-y-2 text-sm text-slate-700">
      {turn.saveError && <p role="alert">Could not save this check to history.</p>}
      {turn.check && <p className="text-xs text-emerald-800">Check saved to history.</p>}
      <details className="rounded-xl bg-slate-50 px-4 py-3">
        <summary className="cursor-pointer font-medium text-[#1246c8]">Sources and model scores</summary>
        <p className="my-3 break-words text-xs">Quoted from {data.evidence.source}</p>
        <p className="text-xs">Scores show model rankings, not clinical risk.</p>
        {data.scores.map(row => <div key={row.disease} className="mt-2 flex justify-between gap-2">
          <span>{row.disease}</span><span>{(row.probability*100).toFixed(2)}%</span>
        </div>)}
        <p className="mb-2 mt-5 font-semibold">Retrieved records</p>
        {data.references.map(row => <details key={row.disease} className="border-t border-slate-200 py-2">
          <summary className="cursor-pointer">{row.disease}</summary>
          <p className="mt-2 leading-relaxed">{row.description}</p>
          <p className="mt-2 text-xs">Cosine distance {row.distance.toFixed(3)}</p>
        </details>)}
      </details>
    </div>
  );
}
