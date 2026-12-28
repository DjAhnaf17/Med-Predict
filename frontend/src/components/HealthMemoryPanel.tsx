"use client";

import { AnalysisStatus } from "./AnalysisStatus";

import { useState, type FormEvent } from "react";
import { BookOpen, Search } from "lucide-react";

interface Citation {
  id: number;
  kind: "PROFILE" | "CHECK" | "PRESCRIPTION";
  title: string;
  date: string;
  excerpt: string;
}

interface MemoryResult {
  mode: "gemini" | "local_retrieval" | "empty";
  answer: string;
  highlights: string[];
  citations: Citation[];
  disclaimer: string;
}

const QUICK_QS = [
  "Summarize my recent symptom checks",
  "What allergies are on my profile?",
  "List medications from my prescriptions",
];

export function HealthMemoryPanel() {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<MemoryResult | null>(null);

  async function ask(raw: string) {
    const q = raw.trim();
    if (busy || q.length < 3) return;
    setBusy(true);
    setResult(null);
    setError("");
    setQuestion(q);
    try {
      const res = await fetch("/api/patient/health-memory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      const json = await res.json();
      if (!res.ok) {
        setError(json.error || "Unable to search your health history.");
        return;
      }
      setResult(json as MemoryResult);
    } catch {
      setError("Network error while searching your records.");
    } finally {
      setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  return (
    <section className="rounded-2xl border border-[#dce5f7] bg-white p-4 shadow-xs sm:p-5 space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
            <BookOpen className="h-4 w-4 text-[#1246c8]" />
            <span>Ask My Health History (Personal RAG)</span>
          </h3>
          <p className="mt-0.5 text-xs text-[#5a6b84]">
            Searches only your own profile, saved checks, and approved prescriptions with numbered citations.
          </p>
        </div>
      </div>

      <form onSubmit={onSubmit} className="flex flex-col gap-2 sm:flex-row">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#6c7d96]" />
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={busy}
            aria-label="Question about your health history"
            maxLength={320}
            placeholder="e.g. Have I had headaches or fever checks before?"
            className="h-10 w-full rounded-xl border border-[#d6e0f2] bg-[#f8faff] pr-3 pl-9 text-xs text-[#0f2544] focus:border-[#1246c8] focus:bg-white focus:outline-none"
          />
        </div>
        <button
          type="submit"
          disabled={busy || question.trim().length < 3}
          className="inline-flex h-10 items-center justify-center gap-1.5 rounded-xl bg-[#1246c8] px-4 text-xs font-semibold text-white hover:bg-[#0e38a4] disabled:opacity-50"
        >
          <span>{busy ? "Searching…" : "Ask"}</span>
        </button>
      </form>
      {busy && <AnalysisStatus kind="history" />}

      <div className="flex flex-wrap gap-1.5">
        {QUICK_QS.map((q) => (
          <button
            key={q}
            type="button"
            disabled={busy}
            onClick={() => void ask(q)}
            className="rounded-full border border-[#dce5f7] bg-[#f8faff] px-2.5 py-1 text-[11px] font-medium text-[#1246c8] hover:bg-[#eff4ff] disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </div>

      {error && (
        <p className="rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </p>
      )}

      {result && (
        <div className="space-y-3 rounded-xl border border-[#e2ebfc] bg-[#f8faff] p-4 text-xs">
          <p className="leading-relaxed text-[#0f2544]">{result.answer}</p>
          {result.citations.length > 0 && (
            <div className="space-y-1.5 border-t border-[#dce5f7] pt-2.5">
              <p className="text-[10.5px] font-semibold uppercase tracking-wide text-[#5a6b84]">
                Cited Records
              </p>
              <div className="grid gap-1.5 sm:grid-cols-2">
                {result.citations.map((c) => (
                  <div
                    key={c.id}
                    className="rounded-lg border border-[#e2ebfc] bg-white px-2.5 py-2 text-[11px]"
                  >
                    <p className="font-semibold text-[#1246c8]">
                      [{c.id}] {c.title}{" "}
                      <span className="font-normal text-[#6c7d96]">· {c.date}</span>
                    </p>
                    <p className="mt-0.5 line-clamp-2 text-[#475569]">
                      {c.excerpt}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
          <p className="text-[10.5px] text-[#6c7d96]">{result.disclaimer}</p>
        </div>
      )}
    </section>
  );
}
