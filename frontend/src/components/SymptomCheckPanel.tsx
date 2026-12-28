"use client";

import { AnalysisStatus } from "./AnalysisStatus";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import {urgent} from "@/lib/assistant";
import {BodyRegions,regions} from "./BodyRegions";
import Link from "next/link";
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  CalendarDays,
  CheckCircle2,
  ExternalLink,
  Activity,
  HeartPulse,
  HelpCircle,
  MapPin,
  Phone,
  Printer,
  Search,
  Stethoscope,
  X,
} from "lucide-react";
import { getClientFollowUpQuestions } from "@/lib/wellbeing";
import { BookSlotModal } from "./BookSlotModal";
import { DoctorAvatar, type DemoDoctor } from "./DoctorsPanel";

interface ClinicalSummary {
  engine: string;
  explanation: string;
  home_care: string[];
  doctor_questions: string[];
}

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

interface GuidelineChunk {
  id: string;
  citation_id?: number;
  content: string;
  source: string;
  score: number;
  confidence?: number;
  evidence_level?: "strong" | "moderate" | "limited";
  metadata?: {
    disease_name?: string;
    section?: string;
    specialty?: string;
    source?: string;
  };
}

interface SymptomCheckPanelProps {
  book?: () => void;
  openWellbeing?: (condition: string) => void;
  onCheckCreated: (check: SavedSymptomCheck) => void;
}

const SEVERITY_OPTIONS = [
  { value: "routine", label: "Routine" },
  { value: "mild", label: "Mild" },
  { value: "moderate", label: "Moderate" },
  { value: "urgent", label: "Urgent" },
] as const;

export function SymptomCheckPanel({
  onCheckCreated,
  book,
  openWellbeing,
}: SymptomCheckPanelProps) {
  const [availableSymptoms, setAvailableSymptoms] = useState<string[]>([]);
  const [loadingVocab, setLoadingVocab] = useState(true);
  const [wakingServer, setWakingServer] = useState(false);
  const [vocabError, setVocabError] = useState<string | null>(null);

  const [area,selectArea]=useState(-1);
  const [duration,setDuration]=useState("");
  const [review,setReview]=useState(false);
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
    recommendedDoctors: DemoDoctor[];
    guidelineChunks: GuidelineChunk[];
    clinicalSummary: ClinicalSummary | null;
    confidenceTier?: "high" | "moderate" | "low" | null;
    confidenceNote?: string | null;
    followUpQuestions?: string[];
    demoDoctorsNotice: string;
    disclaimer: string;
    syntheticModel: boolean;
  } | null>(null);
  const [bookingDoctor, setBookingDoctor] = useState<DemoDoctor | null>(null);

  useEffect(() => {
    let active = true;
    const wakeTimer = setTimeout(() => {
      if (active) setWakingServer(true);
    }, 3000);

    async function loadSymptoms() {
      try {
        const cached = sessionStorage.getItem("med_predict_symptoms_v1");
        if (cached) {
          const parsed = JSON.parse(cached);
          if (Array.isArray(parsed) && parsed.length > 0) {
            setAvailableSymptoms(parsed);
            setLoadingVocab(false);
            clearTimeout(wakeTimer);
            return;
          }
        }
      } catch {}

      try {
        const res = await fetch("/api/symptoms");
        const data = await res.json().catch(() => ({}));
        if (!active) return;
        if (!res.ok) {
          setVocabError(
            data.error ?? "Could not load symptom list from backend."
          );
        } else {
          const list = Array.isArray(data.symptoms) ? data.symptoms : [];
          setAvailableSymptoms(list);
          try {
            if (list.length > 0) {
              sessionStorage.setItem(
                "med_predict_symptoms_v1",
                JSON.stringify(list)
              );
            }
          } catch {}
        }
      } catch {
        if (active) {
          setVocabError(
            "Prediction server is waking up or offline. Please try again in a moment."
          );
        }
      } finally {
        clearTimeout(wakeTimer);
        if (active) {
          setLoadingVocab(false);
          setWakingServer(false);
        }
      }
    }
    loadSymptoms();
    return () => {
      active = false;
      clearTimeout(wakeTimer);
    };
  }, []);

  const filteredSymptoms = useMemo(() => {
    const q = symptomSearch.trim().toLowerCase();
    const list = q
      ? availableSymptoms.filter((s) => s.toLowerCase().includes(q))
      : availableSymptoms;
    return area<0 ? list : list.filter(s=>regions[area].filter.test(s.toLowerCase()));
  }, [availableSymptoms, symptomSearch, area]);

  function toggleSymptom(symptom: string) {
    setReview(false);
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

    if(!review){setReview(true);return}
    if(isSubmitting)return;
    setIsSubmitting(true);
    try {
      const res = await fetch("/api/checks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symptoms: selectedSymptoms,
          severity,
          notes:[duration&&"Duration — "+duration,notes].filter(Boolean).join("\n"),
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
        recommendedDoctors: Array.isArray(data.recommendedDoctors)
          ? data.recommendedDoctors
          : [],
        guidelineChunks: Array.isArray(data.guidelineChunks)
          ? data.guidelineChunks
          : [],
        clinicalSummary: data.clinicalSummary ?? null,
        confidenceTier: data.confidenceTier ?? null,
        confidenceNote: data.confidenceNote ?? null,
        followUpQuestions: Array.isArray(data.followUpQuestions)
          ? data.followUpQuestions
          : [],
        demoDoctorsNotice:
          data.demoDoctorsNotice ??
          "Demo specialist profiles and phone numbers are fictional entries for academic showcase only.",
        disclaimer:
          data.disclaimer ??
          "For informational use only. Always consult a doctor for medical advice.",
        syntheticModel: Boolean(data.syntheticModel),
      });
      onCheckCreated(savedCheck);
      setReview(false);
    } catch {
      setSubmitError("Unable to reach server. Please try again.");
    } finally {
      setIsSubmitting(false);
    }
  }

  function renderDoctorCards(docs: DemoDoctor[]) {
    return (
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <p className="text-xs font-bold text-[#1246c8]">
            Recommended Specialists (Chennai)
          </p>
          <span className="rounded bg-[#fde8c8] px-1.5 py-0.5 text-[9.5px] font-bold uppercase text-[#8f6007]">
            Demo
          </span>
        </div>
        {docs.slice(0, 2).map((doc) => (
          <div
            key={doc.id}
            className="flex items-center justify-between gap-3 rounded-xl bg-white p-3 shadow-sm ring-1 ring-[#e2ebfc]"
          >
            <div className="flex min-w-0 items-center gap-2.5">
              <DoctorAvatar src={doc.photo} name={doc.name} size="sm" />
              <div className="min-w-0">
                <p className="truncate text-xs font-bold text-[#0f2544]">
                  {doc.name}
                </p>
                <p className="truncate text-[10.5px] font-semibold text-[#1246c8]">
                  {doc.specialty}
                </p>
                <p className="truncate text-[10px] text-[#5a6b84]">
                  {doc.area} · {doc.phone}
                </p>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                onClick={() => setBookingDoctor(doc)}
                className="inline-flex h-8 items-center gap-1 rounded-lg border border-[#1246c8]/50 bg-white px-2 text-[10.5px] font-semibold text-[#1246c8] hover:bg-[#eff4ff]"
              >
                <CalendarDays className="h-3 w-3" />
                <span>Book</span>
              </button>
              <a
                href={`tel:${doc.phone.replace(/\s+/g, "")}`}
                aria-label={`Call ${doc.name} (demo)`}
                className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#dce5f7] bg-[#f7f9fe] text-[#1246c8] hover:bg-[#eff4ff]"
              >
                <Phone className="h-3.5 w-3.5" />
              </a>
              <a
                href={doc.map_url}
                target="_blank"
                rel="noopener noreferrer"
                aria-label={`Open ${doc.area} in Maps`}
                className="inline-flex h-8 items-center gap-1 rounded-lg bg-[#1246c8] px-2.5 text-[10.5px] font-semibold text-white hover:bg-[#0e38a4]"
              >
                <MapPin className="h-3 w-3" />
                <span>Map</span>
                <ExternalLink className="h-2.5 w-2.5 opacity-80" />
              </a>
            </div>
          </div>
        ))}
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[1.12fr_0.88fr]">
      {/* Form */}
      <form
        onSubmit={handleSubmit} onChange={()=>setReview(false)} aria-busy={isSubmitting}
        className="med-card-soft flex flex-col gap-5 rounded-2xl p-5 sm:p-6"
      >
        <fieldset disabled={isSubmitting} className="flex min-w-0 flex-col gap-5">
        <div>
          <p className="eyebrow mb-2">{review?"Step 3 · Review":selectedSymptoms.length?"Step 2 · Add details":"Step 1 · Choose symptoms"}</p>
          <h2 className="text-xl font-bold text-[#0f2544]">
            Select your symptoms
          </h2>
          <p className="mt-1 text-xs text-[#5a6b84]">
            Search and pick the symptoms you are experiencing. Results are saved
            to your account history.
          </p>
        </div>

        <BodyRegions selected={area} choose={i=>{selectArea(area===i?-1:i);setSymptomSearch("")}}/>
        <div className="relative">
          <Search
            className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[#7386a3]"
            aria-hidden="true"
          />
          <input
            type="search" aria-label="Search symptoms"
            value={symptomSearch}
            onChange={(e) => setSymptomSearch(e.target.value)}
            placeholder="Search symptoms (e.g. fever, cough, headache)"
            className="h-11 w-full rounded-xl border border-[#dce5f7] bg-white pr-4 pl-10 text-sm text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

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

        <div className="rounded-xl border border-[#e3eaf8] bg-white p-3">
          {loadingVocab ? (
            <div className="flex flex-col items-center justify-center gap-1.5 py-8 text-center text-xs text-[#5a6b84]">
              <div className="flex items-center gap-2">
                <Activity size={17} className="pulse-icon" />
                <span>
                  {wakingServer
                    ? "Waking up prediction server…"
                    : "Loading symptoms…"}
                </span>
              </div>
              {wakingServer && (
                <p className="text-[11px] text-[#7386a3]">
                  Free hosting sleeps after idle time. First load can take
                  30–60s; after that it&apos;s instant.
                </p>
              )}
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
            <div
              data-lenis-prevent
              className="flex max-h-56 flex-wrap gap-1.5 overflow-y-auto pr-1"
            >
              {filteredSymptoms.map((symptom) => {
                const isSelected = selectedSymptoms.includes(symptom);
                return (
                  <button
                    key={symptom}
                    type="button"
                    aria-pressed={isSelected} onClick={() => toggleSymptom(symptom)}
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

        <div className="space-y-2">
          <p className="text-xs font-semibold text-[#0f2544]">Severity</p>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {SEVERITY_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                aria-pressed={severity===opt.value} onClick={() => {setReview(false);setSeverity(opt.value)}}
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

        {(severity==="urgent"||urgent([...selectedSymptoms,notes].join(" ")))&&<p role="alert" className="rounded-xl bg-red-50 text-red-800 p-4 font-bold">Possible emergency. Call local emergency services now. Do not wait for a result.</p>}
        <label className="text-sm font-semibold">How long have you had these symptoms?
          <select value={duration} onChange={e=>setDuration(e.target.value)} className="block w-full mt-2 p-3 border border-slate-300">
            <option value="">Choose duration (optional)</option>
            {["Under 24 hours","1–3 days","4–7 days","Over a week","Over a month"].map(d=><option key={d}>{d}</option>)}
          </select>
        </label>
        <div className="space-y-1.5">
          <label
            htmlFor="symptom-notes"
            className="block text-xs font-semibold text-[#0f2544]"
          >
            Notes (optional)
          </label>
          <textarea
            id="symptom-notes" maxLength={950}
            rows={3}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Anything else you’d like to record?"
            className="w-full rounded-xl border border-[#dce5f7] bg-white p-3 text-sm text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

        {review&&<div className="p-4 rounded-xl bg-blue-50 text-sm space-y-2" role="status">
          <strong>Confirm what will be saved</strong><p>{selectedSymptoms.join(", ")} · {severity} {duration}</p><p>{notes}</p>
          <button type="button" className="text-blue-700 underline" onClick={()=>setReview(false)}>Edit selection</button>
        </div>}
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
            "Checking…"
          ) : (
            <>
              <Stethoscope className="h-4 w-4" />
              <span>{review?"Confirm, run check and save":"Review symptoms"}</span>
            </>
          )}
        </button>
        </fieldset>
      </form>

      {/* Results Column */}
      <div className="med-card-tint flex flex-col gap-4 rounded-2xl p-5 sm:p-6">
        <h2 aria-live="polite" className="text-base font-bold text-[#1246c8]">{isSubmitting?"Checking symptoms":latestResult?"Saved results":"Results"}</h2>

        {isSubmitting ? <AnalysisStatus kind="symptoms" /> : !latestResult ? (
          <div className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-[#c9d9f7] bg-white/60 px-6 py-12 text-center">
            <div className="med-icon-ring flex h-14 w-14 items-center justify-center rounded-full">
              <Stethoscope className="h-6 w-6" aria-hidden="true" />
            </div>
            <p className="mt-4 text-sm font-semibold text-[#0f2544]">
              Ready for a check
            </p>
            <p className="mt-1 max-w-xs text-xs text-[#5a6b84]">
              Review your symptoms and confirm to see ranked
              matches and recommended Chennai specialists.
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
            {latestResult.clinicalSummary && (
              <div className="space-y-2.5 rounded-xl bg-white p-3.5 text-xs shadow-sm ring-1 ring-[#e2ebfc]">
                <div className="flex items-center justify-between gap-2">
                  <p className="font-bold text-[#0f2544]">Quick Summary</p>
                  <span className="rounded bg-[#eff4ff] px-2 py-0.5 text-[9.5px] font-semibold uppercase text-[#1246c8]">
                    {latestResult.clinicalSummary.engine === "medgemma_mlx"
                      ? "MedGemma"
                      : "RAG Grounded"}
                  </span>
                </div>
                <p className="leading-relaxed text-[#3d4f69]">
                  {latestResult.clinicalSummary.explanation}
                </p>
                {latestResult.clinicalSummary.home_care.length > 0 && (
                  <div>
                    <p className="text-[11px] font-semibold text-[#1246c8]">
                      Safe Home Care
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[11px] text-[#4a5d79]">
                      {latestResult.clinicalSummary.home_care.map((tip) => (
                        <li key={tip}>{tip}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {latestResult.clinicalSummary.doctor_questions.length > 0 && (
                  <div>
                    <p className="text-[11px] font-semibold text-[#1246c8]">
                      Questions to Ask Your Doctor
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[11px] text-[#4a5d79]">
                      {latestResult.clinicalSummary.doctor_questions.map((q) => (
                        <li key={q}>{q}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}

            {latestResult.recommendedDoctors.length > 0 &&
              renderDoctorCards(latestResult.recommendedDoctors)}
            <p className="text-xs leading-relaxed text-[#5a6b84]">
              {latestResult.disclaimer}
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            <p className="text-sm">Scores rank model matches and cannot confirm a diagnosis.</p>
            <div className="flex flex-wrap gap-2">
              {openWellbeing && latestResult.check.topCondition && (
                <button
                  type="button"
                  onClick={() => openWellbeing(latestResult.check.topCondition)}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#1246c8] px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-[#0f3aa6]"
                >
                  <HeartPulse className="h-3.5 w-3.5" />
                  <span>Open Well-Being Care Plan</span>
                </button>
              )}
              {book && (
                <button type="button" className="action" onClick={book}>
                  Find an appointment
                </button>
              )}
            </div>
            {(() => {
              const tier =
                latestResult.confidenceTier ??
                (latestResult.check.symptoms.length <= 2
                  ? "low"
                  : (latestResult.check.predictions[0]?.probability ?? 0) >= 0.65
                    ? "high"
                    : "moderate");
              const note =
                latestResult.confidenceNote ??
                (tier === "low"
                  ? "Few or overlapping symptoms were entered. Add more symptoms or duration for a clearer match."
                  : "Scores show pattern similarity within an academic dataset, not a confirmed diagnosis.");
              const questions =
                latestResult.followUpQuestions && latestResult.followUpQuestions.length > 0
                  ? latestResult.followUpQuestions
                  : getClientFollowUpQuestions(
                      latestResult.check.predictions,
                      latestResult.check.symptoms
                    );
              return (
                <div
                  className={`rounded-xl border p-3 text-xs ${
                    tier === "low"
                      ? "border-amber-200 bg-amber-50/70 text-amber-950"
                      : tier === "moderate"
                        ? "border-blue-200 bg-[#eff4ff]/70 text-[#0f2544]"
                        : "border-emerald-200 bg-emerald-50/70 text-emerald-950"
                  }`}
                >
                  <p className="font-semibold capitalize">
                    Match confidence: {tier}
                  </p>
                  <p className="mt-0.5 text-[11px] leading-relaxed opacity-90">
                    {note}
                  </p>
                  {questions.length > 0 && (
                    <div className="mt-2 border-t border-black/10 pt-2">
                      <p className="flex items-center gap-1 text-[11px] font-semibold">
                        <HelpCircle className="h-3.5 w-3.5" />
                        <span>Helpful follow-up checks before seeing a doctor</span>
                      </p>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[11px]">
                        {questions.map((q) => (
                          <li key={q}>{q}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              );
            })()}
            <div className="flex items-center justify-between gap-2 rounded-lg bg-[#e2f5ea] px-3 py-2 text-xs font-medium text-[#167e46]">
              <span className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                <span>Saved to your check history.</span>
              </span>
              <Link
                href={`/reports/${latestResult.check.id}/print`}
                className="inline-flex items-center gap-1 rounded-md bg-white px-2.5 py-1 text-[10.5px] font-semibold text-[#1246c8] shadow-sm hover:bg-[#eff4ff]"
              >
                <Printer className="h-3 w-3" />
                <span>PDF Summary</span>
              </Link>
            </div>

            <div className="space-y-2.5">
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

            {latestResult.clinicalSummary && (
              <div className="space-y-2.5 rounded-xl bg-white p-3.5 text-xs shadow-sm ring-1 ring-[#e2ebfc]">
                <div className="flex items-center justify-between gap-2">
                  <p className="font-bold text-[#0f2544]">Quick Summary</p>
                  <span className="rounded bg-[#eff4ff] px-2 py-0.5 text-[9.5px] font-semibold uppercase text-[#1246c8]">
                    {latestResult.clinicalSummary.engine === "medgemma_mlx"
                      ? "MedGemma"
                      : "RAG Grounded"}
                  </span>
                </div>
                <p className="leading-relaxed text-[#3d4f69]">
                  {latestResult.clinicalSummary.explanation}
                </p>
                {latestResult.clinicalSummary.home_care.length > 0 && (
                  <div>
                    <p className="text-[11px] font-semibold text-[#1246c8]">
                      Safe Home Care
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[11px] text-[#4a5d79]">
                      {latestResult.clinicalSummary.home_care.map((tip) => (
                        <li key={tip}>{tip}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {latestResult.clinicalSummary.doctor_questions.length > 0 && (
                  <div>
                    <p className="text-[11px] font-semibold text-[#1246c8]">
                      Questions to Ask Your Doctor
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[11px] text-[#4a5d79]">
                      {latestResult.clinicalSummary.doctor_questions.map((q) => (
                        <li key={q}>{q}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}

            {latestResult.recommendedDoctors.length > 0 &&
              renderDoctorCards(latestResult.recommendedDoctors)}

            {latestResult.guidelineChunks.length > 0 && (
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="flex items-center gap-1.5 text-xs font-bold text-[#0f2544]">
                    <BookOpen className="h-3.5 w-3.5 text-[#1246c8]" />
                    <span>Care Guidance (Cited RAG Sources)</span>
                  </p>
                  {latestResult.guidelineChunks[0]?.evidence_level && (
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold capitalize ${
                        latestResult.guidelineChunks[0].evidence_level === "strong"
                          ? "bg-emerald-50 text-emerald-700"
                          : latestResult.guidelineChunks[0].evidence_level === "moderate"
                            ? "bg-blue-50 text-blue-700"
                            : "bg-amber-50 text-amber-800"
                      }`}
                    >
                      {latestResult.guidelineChunks[0].evidence_level} evidence
                      {typeof latestResult.guidelineChunks[0].confidence === "number"
                        ? ` · ${latestResult.guidelineChunks[0].confidence}%`
                        : ""}
                    </span>
                  )}
                </div>
                {latestResult.guidelineChunks.slice(0, 3).map((chunk, idx) => (
                  <div
                    key={chunk.id}
                    className="rounded-xl bg-white p-3 text-[11px] leading-relaxed text-[#3d4f69] shadow-sm ring-1 ring-[#e2ebfc]"
                  >
                    <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                      <p className="text-[10px] font-semibold text-[#1246c8]">
                        <span className="mr-1 rounded bg-[#eff4ff] px-1.5 py-0.5 font-mono">
                          [{chunk.citation_id ?? idx + 1}]
                        </span>
                        {chunk.metadata?.disease_name ?? "Guideline"} ·{" "}
                        {chunk.metadata?.section ?? "Info"} ({chunk.source})
                      </p>
                      {typeof chunk.confidence === "number" && (
                        <span className="font-mono text-[10px] text-[#6c7d96]">
                          {chunk.confidence}% match
                        </span>
                      )}
                    </div>
                    <p className="line-clamp-4 whitespace-pre-line">
                      {chunk.content}
                    </p>
                  </div>
                ))}
              </div>
            )}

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

      {bookingDoctor && (
        <BookSlotModal
          doctor={bookingDoctor}
          onClose={() => setBookingDoctor(null)}
        />
      )}
    </div>
  );
}
