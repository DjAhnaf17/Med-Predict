"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Search,
  Stethoscope,
  X,
} from "lucide-react";

export interface CheckPrediction {
  disease: string;
  probability: number;
}

export interface SavedSymptomCheck {
  id: string;
  symptoms: string[];
  notes: string;
  severity: string;
  topCondition: string;
  predictions: CheckPrediction[];
  isEmergency: boolean;
  emergencyReason: string | null;
  createdAt: string;
}

interface SymptomCheckPanelProps {
  onCheckCreated: (check: SavedSymptomCheck) => void;
}

const SEVERITY_OPTIONS = [
  { value: "routine", label: "Routine" },
  { value: "mild", label: "Mild" },
  { value: "moderate", label: "Moderate" },
  { value: "urgent", label: "Urgent" },
] as const;

export function SymptomCheckPanel({ onCheckCreated }: SymptomCheckPanelProps) {
  const [availableSymptoms, setAvailableSymptoms] = useState<string[]>([]);
  const [loadingVocab, setLoadingVocab] = useState(true);
  const [vocabError, setVocabError] = useState<string | null>(null);

  const [symptomSearch, setSymptomSearch] = useState("");
  const [selectedSymptoms, setSelectedSymptoms] = useState<string[]>([]);
  const [severity, setSeverity] = useState<
    "routine" | "mild" | "moderate" | "urgent"
  >("mild");
  const [notes, setNotes] = useState("");

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [latestResult, setLatestResult] = useState<{
    check: SavedSymptomCheck;
    disclaimer: string;
    syntheticModel: boolean;
  } | null>(null);

  useEffect(() => {
    let active = true;
    async function loadSymptoms() {
      try {
        const res = await fetch("/api/symptoms");
        const data = await res.json().catch(() => ({}));
        if (!active) return;
        if (!res.ok) {
          setVocabError(
            data.error ?? "Could not load symptom list from backend."
          );
        } else {
          setAvailableSymptoms(
            Array.isArray(data.symptoms) ? data.symptoms : []
          );
        }
      } catch {
        if (active) {
          setVocabError(
            "Prediction server is offline. Make sure FastAPI is running on port 8000."
          );
        }
      } finally {
        if (active) setLoadingVocab(false);
      }
    }
    loadSymptoms();
    return () => {
      active = false;
    };
  }, []);

  const filteredSymptoms = useMemo(() => {
    const q = symptomSearch.trim().toLowerCase();
    const list = q
      ? availableSymptoms.filter((s) => s.toLowerCase().includes(q))
      : availableSymptoms;
    return list.slice(0, 60);
  }, [availableSymptoms, symptomSearch]);

  function toggleSymptom(symptom: string) {
    setSelectedSymptoms((prev) =>
      prev.includes(symptom)
        ? prev.filter((item) => item !== symptom)
        : [...prev, symptom]
    );
    setSubmitError(null);
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setSubmitError(null);

    if (selectedSymptoms.length === 0) {
      setSubmitError("Pick at least one symptom first.");
      return;
    }

    setIsSubmitting(true);
    try {
      const res = await fetch("/api/checks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symptoms: selectedSymptoms,
          severity,
          notes,
          top_k: 5,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setSubmitError(data.error ?? "Could not run check right now.");
        return;
      }

      const savedCheck = data.check as SavedSymptomCheck;
      setLatestResult({
        check: savedCheck,
        disclaimer:
          data.disclaimer ??
          "For informational use only. Always consult a doctor for medical advice.",
        syntheticModel: Boolean(data.syntheticModel),
      });
      onCheckCreated(savedCheck);
    } catch {
      setSubmitError("Unable to reach server. Please try again.");
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[1.15fr_0.85fr]">
      {/* Form */}
      <form
        onSubmit={handleSubmit}
        className="med-card-soft flex flex-col gap-5 rounded-2xl p-5 sm:p-6"
      >
        <div>
          <h2 className="text-base font-bold text-[#0f2544]">
            Select your symptoms
          </h2>
          <p className="mt-1 text-xs text-[#5a6b84]">
            Search and pick the symptoms you are experiencing. Results are saved
            to your account history.
          </p>
        </div>

        {/* Search input */}
        <div className="relative">
          <Search
            className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[#7386a3]"
            aria-hidden="true"
          />
          <input
            type="search"
            value={symptomSearch}
            onChange={(e) => setSymptomSearch(e.target.value)}
            placeholder="Search symptoms (e.g. fever, cough, headache)"
            className="h-11 w-full rounded-xl border border-[#dce5f7] bg-white pr-4 pl-10 text-sm text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

        {/* Selected Pills */}
        {selectedSymptoms.length > 0 && (
          <div className="space-y-1.5">
            <p className="text-[11px] font-semibold text-[#1246c8]">
              Selected ({selectedSymptoms.length})
            </p>
            <div className="flex flex-wrap gap-1.5">
              {selectedSymptoms.map((symptom) => (
                <button
                  key={symptom}
                  type="button"
                  onClick={() => toggleSymptom(symptom)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#1246c8] px-2.5 py-1 text-xs font-medium text-white transition hover:bg-[#0e38a4]"
                >
                  <span className="capitalize">{symptom}</span>
                  <X className="h-3 w-3" aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Symptom Chips */}
        <div className="rounded-xl border border-[#e3eaf8] bg-white p-3">
          {loadingVocab ? (
            <div className="flex items-center justify-center gap-2 py-8 text-xs text-[#5a6b84]">
              <Loader2 className="h-4 w-4 animate-spin text-[#1246c8]" />
              <span>Loading symptoms…</span>
            </div>
          ) : vocabError ? (
            <div className="flex items-start gap-2 rounded-lg bg-[#fef1ee] p-3 text-xs text-[#a63421]">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{vocabError}</span>
            </div>
          ) : filteredSymptoms.length === 0 ? (
            <p className="py-6 text-center text-xs text-[#6c7d96]">
              No matching symptoms found.
            </p>
          ) : (
            <div className="flex max-h-56 flex-wrap gap-1.5 overflow-y-auto pr-1">
              {filteredSymptoms.map((symptom) => {
                const isSelected = selectedSymptoms.includes(symptom);
                return (
                  <button
                    key={symptom}
                    type="button"
                    onClick={() => toggleSymptom(symptom)}
                    className={`rounded-lg px-2.5 py-1.5 text-xs font-medium capitalize transition ${
                      isSelected
                        ? "bg-[#1246c8] text-white"
                        : "bg-[#eff4ff] text-[#2a3f5e] hover:bg-[#dce7fc] hover:text-[#1246c8]"
                    }`}
                  >
                    {symptom}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Severity */}
        <div className="space-y-2">
          <p className="text-xs font-semibold text-[#0f2544]">Severity</p>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {SEVERITY_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setSeverity(opt.value)}
                className={`h-9 rounded-lg border text-xs font-semibold transition ${
                  severity === opt.value
                    ? "border-[#1246c8] bg-[#1246c8] text-white"
                    : "border-[#dce5f7] bg-white text-[#4a5d79] hover:border-[#1246c8]/50 hover:text-[#1246c8]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Notes */}
        <div className="space-y-1.5">
          <label
            htmlFor="symptom-notes"
            className="block text-xs font-semibold text-[#0f2544]"
          >
            Notes (optional)
          </label>
          <textarea
            id="symptom-notes"
            rows={3}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="How long have you had these symptoms?"
            className="w-full rounded-xl border border-[#dce5f7] bg-white p-3 text-sm text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

        {submitError && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-xl border border-[#f2b5a8] bg-[#fef1ee] px-3.5 py-2.5 text-xs text-[#a63421]"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{submitError}</span>
          </div>
        )}

        <button
          type="submit"
          disabled={isSubmitting || loadingVocab}
          className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-5 text-sm font-semibold text-white shadow-md shadow-[#1246c8]/20 transition hover:bg-[#0e38a4] disabled:cursor-not-allowed disabled:opacity-65"
        >
          {isSubmitting ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Checking…</span>
            </>
          ) : (
            <>
              <Stethoscope className="h-4 w-4" />
              <span>Run Check</span>
            </>
          )}
        </button>
      </form>

      {/* Results Column */}
      <div className="med-card-tint flex flex-col gap-4 rounded-2xl p-5 sm:p-6">
        <h2 className="text-base font-bold text-[#1246c8]">Results</h2>

        {!latestResult ? (
          <div className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-[#c9d9f7] bg-white/60 px-6 py-12 text-center">
            <div className="med-icon-ring flex h-14 w-14 items-center justify-center rounded-full">
              <Stethoscope className="h-6 w-6" aria-hidden="true" />
            </div>
            <p className="mt-4 text-sm font-semibold text-[#0f2544]">
              Ready for a check
            </p>
            <p className="mt-1 max-w-xs text-xs text-[#5a6b84]">
              Choose your symptoms on the left and click Run Check to see ranked
              matches.
            </p>
          </div>
        ) : latestResult.check.isEmergency ? (
          <div className="space-y-4">
            <div
              role="alert"
              className="rounded-xl border border-[#f2b5a8] bg-[#fef1ee] p-4 text-[#a63421]"
            >
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#d14d35]" />
                <div>
                  <p className="text-sm font-bold">Emergency Warning</p>
                  <p className="mt-1 text-xs leading-relaxed">
                    {latestResult.check.emergencyReason ??
                      "These symptoms may need urgent medical care."}
                  </p>
                </div>
              </div>
            </div>
            <p className="text-xs leading-relaxed text-[#5a6b84]">
              {latestResult.disclaimer}
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="flex items-center gap-2 rounded-lg bg-[#e2f5ea] px-3 py-2 text-xs font-medium text-[#167e46]">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>Saved to your check history.</span>
            </div>

            <div className="space-y-3">
              {latestResult.check.predictions.map((pred, idx) => {
                const pct = Math.max(2, Math.round(pred.probability * 100));
                return (
                  <div
                    key={pred.disease}
                    className="rounded-xl bg-white p-3.5 shadow-sm ring-1 ring-[#e2ebfc]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-[#0f2544]">
                        {idx + 1}. {pred.disease}
                      </span>
                      <span className="rounded-md bg-[#eff4ff] px-2 py-0.5 text-xs font-semibold text-[#1246c8]">
                        {Math.round(pred.probability * 100)}%
                      </span>
                    </div>
                    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[#e6edf9]">
                      <div
                        className={`h-full rounded-full ${
                          idx === 0 ? "bg-[#1246c8]" : "bg-[#5a84e8]"
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            {latestResult.syntheticModel && (
              <p className="rounded-lg bg-[#fdf3df] px-3 py-2 text-[11px] text-[#8f6007]">
                Note: The current local ML file is a synthetic demo model.
              </p>
            )}

            <p className="text-[11px] leading-relaxed text-[#5a6b84]">
              {latestResult.disclaimer}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
