"use client";

import { AnalysisStatus } from "./AnalysisStatus";

import { useState, type ChangeEvent, type DragEvent } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Pill,
  ScanLine,
  ShieldAlert,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";

interface ScanFinding {
  name: string;
  value: string;
  unit: string;
  referenceRange: string;
  status: "normal" | "low" | "high" | "critical";
  explanation: string;
}

interface ScanMedication {
  name: string;
  dosage: string;
  frequency: string;
  purpose: string;
}

interface ScanResult {
  documentType: "lab_report" | "prescription" | "other";
  summary: string;
  findings: ScanFinding[];
  medications: ScanMedication[];
  redFlags: string[];
  questionsForDoctor: string[];
  disclaimer: string;
}

const STATUS_META: Record<
  ScanFinding["status"],
  { label: string; badge: string; bar: string; width: string }
> = {
  normal: {
    label: "Normal",
    badge: "bg-emerald-50 text-emerald-700 border-emerald-200",
    bar: "bg-emerald-500",
    width: "w-[55%]",
  },
  low: {
    label: "Low",
    badge: "bg-amber-50 text-amber-800 border-amber-200",
    bar: "bg-amber-500",
    width: "w-[28%]",
  },
  high: {
    label: "High",
    badge: "bg-orange-50 text-orange-800 border-orange-200",
    bar: "bg-orange-500",
    width: "w-[82%]",
  },
  critical: {
    label: "Urgent",
    badge: "bg-rose-50 text-rose-800 border-rose-200",
    bar: "bg-rose-600",
    width: "w-full",
  },
};

export function ReportScannerPanel() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [context, setContext] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ScanResult | null>(null);
  const [dragging, setDragging] = useState(false);

  function pickFile(next: File | null) {
    if (busy) return;
    setError("");
    setResult(null);
    setFile(null);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
    }
    if (!next) {
      setFile(null);
      return;
    }
    const allowed = ["image/jpeg", "image/png", "image/webp", "application/pdf"];
    if (!allowed.includes(next.type)) {
      setError("Please upload a JPG, PNG, WebP image or a PDF file.");
      return;
    }
    if (next.size > 4 * 1024 * 1024) {
      setError("File must be smaller than 4 MB.");
      return;
    }
    setFile(next);
    if (next.type.startsWith("image/")) {
      setPreviewUrl(URL.createObjectURL(next));
    }
  }

  function onFileChange(e: ChangeEvent<HTMLInputElement>) {
    pickFile(e.target.files?.[0] ?? null);
  }

  function onDrop(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    setDragging(false);
    pickFile(e.dataTransfer.files?.[0] ?? null);
  }

  async function runScan() {
    if (busy || !file) return;
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      if (context.trim()) form.append("context", context.trim());

      const res = await fetch("/api/patient/scan-report", {
        method: "POST",
        body: form,
      });
      const json = await res.json();
      if (!res.ok) {
        setError(json.error || "Could not analyze document.");
        return;
      }
      setResult(json as ScanResult);
    } catch {
      setError("Network error while analyzing your document. Please retry.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#dce5f7] bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="inline-flex items-center gap-1.5 rounded-full bg-[#eff4ff] px-3 py-1 text-xs font-semibold text-[#1246c8]">
              <ScanLine size={13} /> Gemini 2.5 Flash Vision
            </p>
            <h2 className="mt-2 text-xl font-bold text-[#0f2544]">
              Lab Report &amp; Prescription Scanner
            </h2>
            <p className="mt-1 text-sm text-[#5a6b84]">
              Upload a blood test PDF or prescription photo for plain-English explanations, out-of-range flags, and questions to ask your doctor. Files are processed in memory and never stored.
            </p>
          </div>
          {file && (
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                pickFile(null);
                setContext("");
              }}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#dce5f7] px-3 py-2 text-xs font-semibold text-[#5a6b84] hover:bg-[#f4f7fc]"
            >
              <Trash2 size={14} /> Clear
            </button>
          )}
        </div>

        <div className="mt-5 grid gap-5 lg:grid-cols-[1.2fr_1fr]">
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop} aria-busy={busy} data-scanning={busy}
            className={`flex min-h-[200px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition ${
              dragging
                ? "border-[#1246c8] bg-[#eff4ff]"
                : "border-[#c7d6f2] bg-[#f8faff] hover:border-[#1246c8]/60"
            }`}
          >
            <input
              type="file" disabled={busy} aria-label="Upload a report or prescription"
              accept="image/jpeg,image/png,image/webp,application/pdf"
              onChange={onFileChange}
              className="sr-only"
            />
            {previewUrl ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={previewUrl}
                alt="Uploaded document preview"
                className="max-h-44 rounded-xl border border-[#dce5f7] object-contain shadow-sm"
              />
            ) : file ? (
              <div className="flex flex-col items-center gap-2 text-[#1246c8]">
                <FileText size={36} />
                <p className="text-sm font-semibold text-[#0f2544]">{file.name}</p>
                <p className="text-xs text-[#5a6b84]">
                  {(file.size / 1024).toFixed(0)} KB · PDF ready to scan
                </p>
              </div>
            ) : (
              <>
                <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#eff4ff] text-[#1246c8]">
                  <Upload size={22} />
                </div>
                <p className="mt-3 text-sm font-semibold text-[#0f2544]">
                  Drop a lab report or prescription here
                </p>
                <p className="mt-1 text-xs text-[#5a6b84]">
                  JPG, PNG, WebP, or PDF · Max 4 MB · Privacy-first (no storage)
                </p>
              </>
            )}
          </label>

          <div className="flex flex-col justify-between gap-4">
            <label className="block">
              <span className="text-xs font-semibold uppercase tracking-wide text-[#5a6b84]">
                Optional context (no name/phone)
              </span>
              <textarea
                rows={4}
                disabled={busy}
                maxLength={400}
                value={context}
                onChange={(e) => setContext(e.target.value)}
                placeholder="e.g. Routine thyroid checkup, feeling tired this week..."
                className="mt-1.5 w-full rounded-xl border border-[#d6e0f2] bg-white p-3 text-sm text-[#0f2544] focus:border-[#1246c8] focus:outline-none"
              />
            </label>

            <button
              type="button"
              disabled={!file || busy}
              onClick={runScan}
              className="inline-flex min-h-11 items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-[#0f3aa6] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {busy ? (
                "Analyzing document…"
              ) : (
                <>
                  <Sparkles size={16} /> Scan &amp; Explain Report
                </>
              )}
            </button>
          </div>
        </div>

        {busy && <AnalysisStatus kind="report" />}
        {error && (
          <div className="mt-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            <p className="flex items-center gap-2 font-medium">
              <AlertTriangle size={16} /> {error}
            </p>
          </div>
        )}
      </div>

      {result && (
        <div className="space-y-5">
          {result.redFlags.length > 0 && (
            <div className="rounded-2xl border border-rose-200 bg-rose-50 p-5 text-rose-900">
              <p className="flex items-center gap-2 text-sm font-bold">
                <ShieldAlert size={18} /> Urgent items to review promptly
              </p>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
                {result.redFlags.map((flag, i) => (
                  <li key={i}>{flag}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="rounded-2xl border border-[#dce5f7] bg-white p-6 shadow-sm">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-bold text-[#0f2544]">
                Plain-English Summary
              </h3>
              <span className="rounded-full bg-[#eff4ff] px-2.5 py-0.5 text-xs font-semibold capitalize text-[#1246c8]">
                {result.documentType.replace("_", " ")}
              </span>
            </div>
            <p className="mt-2 text-sm leading-relaxed text-[#334155]">
              {result.summary}
            </p>
          </div>

          {result.findings.length > 0 && (
            <div className="rounded-2xl border border-[#dce5f7] bg-white p-6 shadow-sm">
              <h3 className="text-base font-bold text-[#0f2544]">
                Lab Values &amp; Out-of-Range Flags
              </h3>
              <div className="mt-4 space-y-3">
                {result.findings.map((f, i) => {
                  const meta = STATUS_META[f.status] ?? STATUS_META.normal;
                  return (
                    <div
                      key={i}
                      className="rounded-xl border border-[#e5ecf8] bg-[#fafcff] p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="text-sm font-bold text-[#0f2544]">
                          {f.name}{" "}
                          <span className="font-mono font-semibold text-[#1246c8]">
                            {f.value} {f.unit}
                          </span>
                        </p>
                        <span
                          className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${meta.badge}`}
                        >
                          {meta.label}
                        </span>
                      </div>
                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#e5ecf8]">
                        <div className={`h-full rounded-full ${meta.bar} ${meta.width}`} />
                      </div>
                      <p className="mt-2 text-xs text-[#5a6b84]">
                        Range: {f.referenceRange} · {f.explanation}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {result.medications.length > 0 && (
            <div className="rounded-2xl border border-[#dce5f7] bg-white p-6 shadow-sm">
              <h3 className="flex items-center gap-2 text-base font-bold text-[#0f2544]">
                <Pill size={18} className="text-[#1246c8]" /> Extracted Medications
              </h3>
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                {result.medications.map((m, i) => (
                  <div
                    key={i}
                    className="rounded-xl border border-[#e5ecf8] bg-[#f8faff] p-3.5"
                  >
                    <p className="text-sm font-bold text-[#0f2544]">{m.name}</p>
                    <p className="mt-0.5 text-xs font-medium text-[#1246c8]">
                      {m.dosage} · {m.frequency}
                    </p>
                    <p className="mt-1 text-xs text-[#5a6b84]">{m.purpose}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {result.questionsForDoctor.length > 0 && (
            <div className="rounded-2xl border border-[#dce5f7] bg-white p-6 shadow-sm">
              <h3 className="flex items-center gap-2 text-base font-bold text-[#0f2544]">
                <CheckCircle2 size={18} className="text-emerald-600" /> Questions to Ask Your Doctor
              </h3>
              <ul className="mt-3 list-disc space-y-1.5 pl-5 text-sm text-[#334155]">
                {result.questionsForDoctor.map((q, i) => (
                  <li key={i}>{q}</li>
                ))}
              </ul>
            </div>
          )}

          <p className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
            {result.disclaimer}
          </p>
        </div>
      )}
    </div>
  );
}
