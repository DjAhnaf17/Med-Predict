"use client";

import { useEffect, useState, type FormEvent } from "react";
import dynamic from "next/dynamic";
import {
  Activity,
  AlertTriangle,
  Loader2,
  MapPin,
  Send,
  Sparkles,
} from "lucide-react";
import type { HotspotPoint } from "./AdminOutbreakMap";

const AdminOutbreakMap = dynamic(
  () => import("./AdminOutbreakMap").then((m) => m.AdminOutbreakMap),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-[380px] items-center justify-center rounded-2xl border border-[#dce5f7] bg-[#f8faff] text-sm text-[#5a6b84]">
        Loading Chennai hotspot map…
      </div>
    ),
  },
);

interface CopilotAnswer {
  mode: "gemini" | "local_analytics";
  answer: string;
  highlights: string[];
  chartTitle: string;
  chartData: { label: string; value: number }[];
  suggestedActions: string[];
}

const QUICK_PROMPTS = [
  "Which conditions spiked most in the last 14 days?",
  "Summarize pending bookings and doctor verification backlog.",
  "How many urgent or emergency checks were flagged recently?",
  "Which Chennai areas have the highest booking demand?",
];

export function AdminCopilotPanel() {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [answer, setAnswer] = useState<CopilotAnswer | null>(null);
  const [hotspots, setHotspots] = useState<HotspotPoint[]>([]);
  const [hotspotNote, setHotspotNote] = useState("");

  useEffect(() => {
    let active = true;
    fetch("/api/admin/outbreaks", { cache: "no-store" })
      .then((res) => res.json())
      .then((data) => {
        if (!active) return;
        if (Array.isArray(data.hotspots)) setHotspots(data.hotspots);
        if (typeof data.disclaimer === "string") setHotspotNote(data.disclaimer);
      })
      .catch(() => {
        if (active) setHotspotNote("Unable to load hotspot overlay right now.");
      });
    return () => {
      active = false;
    };
  }, []);

  async function ask(q: string) {
    const trimmed = q.trim();
    if (trimmed.length < 3) return;
    setBusy(true);
    setError("");
    setQuestion(trimmed);
    try {
      const res = await fetch("/api/admin/copilot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed }),
      });
      const json = await res.json();
      if (!res.ok) {
        setError(json.error || "Could not run copilot query.");
        return;
      }
      setAnswer(json as CopilotAnswer);
    } catch {
      setError("Network error while querying AI Copilot.");
    } finally {
      setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  const maxChart = Math.max(
    1,
    ...(answer?.chartData.map((d) => d.value) ?? [1]),
  );

  return (
    <div className="space-y-6">
      {/* Ask Your Platform Copilot */}
      <section className="rounded-2xl border border-[#dce5f7] bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <p className="inline-flex items-center gap-1.5 rounded-full bg-[#eff4ff] px-3 py-1 text-xs font-semibold text-[#1246c8]">
              <Sparkles size={13} /> Zero-PII Operations Copilot
            </p>
            <h2 className="mt-2 text-xl font-bold text-[#0f2544]">
              Ask Your Data
            </h2>
            <p className="mt-1 text-sm text-[#5a6b84]">
              Ask natural-language questions across anonymized Supabase aggregates. Personal patient details never leave the database.
            </p>
          </div>
        </div>

        <form onSubmit={onSubmit} className="flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            maxLength={400}
            placeholder="e.g. Which symptoms spiked in Chennai over the last 14 days?"
            className="min-h-11 flex-1 rounded-xl border border-[#d6e0f2] bg-[#f8faff] px-4 text-sm text-[#0f2544] focus:border-[#1246c8] focus:bg-white focus:outline-none"
          />
          <button
            type="submit"
            disabled={busy || question.trim().length < 3}
            className="inline-flex min-h-11 items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-5 text-sm font-semibold text-white hover:bg-[#0f3aa6] disabled:opacity-50"
          >
            {busy ? <Loader2 size={16} className="animate-spin" /> : <Send size={15} />}
            Ask Copilot
          </button>
        </form>

        <div className="flex flex-wrap gap-2">
          {QUICK_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              disabled={busy}
              onClick={() => void ask(prompt)}
              className="rounded-full border border-[#dce5f7] bg-[#f8faff] px-3 py-1.5 text-xs font-medium text-[#1246c8] hover:bg-[#eff4ff] disabled:opacity-50"
            >
              {prompt}
            </button>
          ))}
        </div>

        {error && (
          <p className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            <AlertTriangle size={16} /> {error}
          </p>
        )}

        {answer && (
          <div className="grid gap-5 rounded-2xl border border-[#e5ecf8] bg-[#fafcff] p-5 lg:grid-cols-[1.2fr_1fr]">
            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <span className="rounded-full bg-[#e2f5ea] px-2.5 py-0.5 text-[11px] font-semibold text-[#167e46]">
                  {answer.mode === "gemini"
                    ? "Gemini 2.5 Flash · Grounded"
                    : "Local Analytics Fallback"}
                </span>
              </div>
              <p className="text-sm leading-relaxed text-[#0f2544]">
                {answer.answer}
              </p>
              {answer.highlights.length > 0 && (
                <ul className="list-disc space-y-1 pl-5 text-xs text-[#334155]">
                  {answer.highlights.map((h, i) => (
                    <li key={i}>{h}</li>
                  ))}
                </ul>
              )}
              {answer.suggestedActions.length > 0 && (
                <div className="rounded-xl border border-[#dce5f7] bg-white p-3">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-[#1246c8]">
                    Recommended Actions
                  </p>
                  <ul className="mt-1.5 space-y-1 text-xs text-[#334155]">
                    {answer.suggestedActions.map((a, i) => (
                      <li key={i}>• {a}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            {answer.chartData.length > 0 && (
              <div className="rounded-xl border border-[#dce5f7] bg-white p-4">
                <p className="flex items-center gap-1.5 text-xs font-bold text-[#0f2544]">
                  <Activity size={14} className="text-[#1246c8]" />
                  {answer.chartTitle || "Breakdown"}
                </p>
                <div className="mt-4 space-y-3">
                  {answer.chartData.map((row) => (
                    <div key={row.label} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="truncate pr-2 font-medium text-[#334155]">
                          {row.label}
                        </span>
                        <span className="font-mono font-bold text-[#1246c8]">
                          {row.value}
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#eff4ff]">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-[#1246c8] to-[#22d3ee]"
                          style={{
                            width: `${Math.max(4, Math.round((row.value / maxChart) * 100))}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Outbreak Hotspot Map */}
      <section className="rounded-2xl border border-[#dce5f7] bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-2 text-lg font-bold text-[#0f2544]">
              <MapPin size={18} className="text-[#1246c8]" /> Chennai Symptom &amp; Outbreak Radar
            </h3>
            <p className="mt-0.5 text-xs text-[#5a6b84]">{hotspotNote}</p>
          </div>
          <div className="flex items-center gap-3 text-[11px] font-semibold">
            <span className="inline-flex items-center gap-1 text-[#0f766e]">
              <span className="h-2.5 w-2.5 rounded-full bg-[#14b8a6]" /> Normal
            </span>
            <span className="inline-flex items-center gap-1 text-[#b45309]">
              <span className="h-2.5 w-2.5 rounded-full bg-[#f59e0b]" /> Watch
            </span>
            <span className="inline-flex items-center gap-1 text-[#be123c]">
              <span className="h-2.5 w-2.5 rounded-full bg-[#e11d48]" /> Surge
            </span>
          </div>
        </div>

        <AdminOutbreakMap hotspots={hotspots} />

        {hotspots.length > 0 && (
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {hotspots.slice(0, 4).map((h) => (
              <div
                key={h.area}
                className="rounded-xl border border-[#e5ecf8] bg-[#f8faff] p-3 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold text-[#0f2544]">{h.area}</span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                      h.level === "surge"
                        ? "bg-rose-100 text-rose-700"
                        : h.level === "watch"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-teal-100 text-teal-800"
                    }`}
                  >
                    {h.riskScore}
                  </span>
                </div>
                <p className="mt-1 truncate text-[#5a6b84]">{h.topCondition}</p>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
