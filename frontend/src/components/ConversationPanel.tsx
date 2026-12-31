"use client";

import { languages, translate, type Language } from "@/lib/sam";
import dynamic from "next/dynamic";
import type { DashboardUser } from "./DashboardClient";
import DietPanel, { useDietSession } from "./DietPanel";
import {
  needsDietReview,
  mealReply,
  routeMessage,
  smallTalkFallback,
  urgent,
  type Assistant,
} from "@/lib/assistant";
import { SymptomChat, type ChatEntry } from "./SymptomChat";
import type { SamVoiceHandle } from "./SamVoice";
import { AgentResults, readTurn, type AgentTurn } from "./AgentResults";
import { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Loader2, Search, X } from "lucide-react";

import type { SavedSymptomCheck } from "./SymptomCheckPanel";

const WeeklyDiet = dynamic(() => import("./WeeklyDiet"), {
  loading: () => <p role="status">Opening food chart…</p>,
});
const BookingAssistant = dynamic(() => import("./BookingAssistant"), {
  loading: () => <p role="status">Opening appointments…</p>,
});
interface ConversationPanelProps {
  startDiet?: boolean;
  patient?: {
    openReports: () => void;
    openHistory: () => void;
    profile: DashboardUser["patientProfile"];
    checks: SavedSymptomCheck[];
    openAppointments: () => void;
  };
  onCheckCreated: (check: SavedSymptomCheck) => void;
}

const SEVERITY_OPTIONS = [
  { value: "routine", label: "Routine" },
  { value: "mild", label: "Mild" },
  { value: "moderate", label: "Moderate" },
  { value: "urgent", label: "Urgent" },
] as const;

export function ConversationPanel({
  onCheckCreated,
  patient,
  startDiet,
}: ConversationPanelProps) {
  const [active, activate] = useState<Assistant>(
    startDiet ? "weekly" : "symptoms",
  );
  const [reviewVersion, reviewAgain] = useState(0);
  const [menu, setMenu] = useState<string[][]>();
  const [warning, warn] = useState(false);
  const [bookingBusy, lockBooking] = useState(false);
  const diet = useDietSession(patient?.profile ?? null);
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
  const [turn, setTurn] = useState<AgentTurn | null>(null);
  const [steps, setSteps] = useState<string[]>([]);
  const [message, setMessage] = useState("");
  const [attempts, setAttempts] = useState(0);

  const [language, setLanguage] = useState<Language>("English");
  const [languageError, setLanguageError] = useState("");
  const [entries, setEntries] = useState<ChatEntry[]>([]);
  const voiceRef = useRef<SamVoiceHandle | null>(null);
  const [suggestedTool, setSuggestedTool] = useState<
    "symptoms" | "weekly" | "booking" | "reports" | null
  >(null);
  const [pending, setPending] = useState<string | null>(null);

  function clearResults() {
    setTurn(null);
    setSteps([]);
    setSubmitError(null);
  }

  function reset() {
    setLanguageError("");
    setMenu(undefined);
    warn(false);
    activate("symptoms");
    diet.reset();
    clearResults();
    setMessage("");
    setAttempts(0);
    setEntries([]);
    setSuggestedTool(null);
    setPending(null);
    setNotes("");
    setSelectedSymptoms([]);
    setSeverity("mild");
    setSymptomSearch("");
  }

  useEffect(() => {
    if (active !== "symptoms" || !loadingVocab) return;
    let mounted = true;
    async function loadSymptoms() {
      try {
        const res = await fetch("/api/symptoms");
        const data = await res.json().catch(() => ({}));
        if (!mounted) return;
        if (!res.ok) {
          setVocabError(
            data.error ?? "Could not load symptom list from backend.",
          );
        } else {
          setAvailableSymptoms(
            Array.isArray(data.symptoms) ? data.symptoms : [],
          );
        }
      } catch {
        if (mounted) {
          setVocabError(
            "Symptom search is unavailable. Please try again later.",
          );
        }
      } finally {
        if (mounted) setLoadingVocab(false);
      }
    }
    loadSymptoms();
    return () => {
      mounted = false;
    };
  }, [active, loadingVocab]);

  const filteredSymptoms = useMemo(() => {
    const q = symptomSearch.trim().toLowerCase();
    const list = q
      ? availableSymptoms.filter((s) => s.toLowerCase().includes(q))
      : availableSymptoms;
    return list.slice(0, 60);
  }, [availableSymptoms, symptomSearch]);

  function toggleSymptom(symptom: string) {
    clearResults();
    setPending(null);
    setAttempts(0);
    setSelectedSymptoms((prev) =>
      prev.includes(symptom)
        ? prev.filter((item) => item !== symptom)
        : [...prev, symptom],
    );
    setSubmitError(null);
  }

  function blocked(text: string) {
    if (
      severity === "urgent" ||
      /سینے میں درد|سانس لینے میں دشواری|سانس نہیں آ رہی|सीने में दर्द|छाती में दर्द|सांस लेने में दिक्कत|साँस लेने में कठिनाई|நெஞ்சு வலி|மார்பு வலி|மூச்சுத்திணறல்|மூச்சு விட முடியவில்லை/.test(
        text,
      ) ||
      urgent([text, notes, ...selectedSymptoms].join(" "))
    ) {
      warn(true);
      return true;
    }
    return false;
  }

  async function answer(text: string): Promise<ChatEntry> {
    if (language !== "English") {
      try {
        return {
          speaker: "Assistant",
          text: await translate(text, language),
          original: text,
          language,
        };
      } catch {
        setLanguageError("Translation unavailable. Showing the English reply.");
      }
    }
    return { speaker: "Assistant", text, language: "English" };
  }

  async function switchTo(tool: Assistant, text = "", original = text) {
    if (blocked(message) || bookingBusy || isSubmitting) return;
    const review = needsDietReview(text);
    if (tool !== "weekly" || review) setMenu(undefined);
    if (review) {
      diet.reset();
      reviewAgain((version) => version + 1);
    }
    activate(tool);
    setSubmitError(null);
    if (!text) return;
    if (tool === "meals") diet.ask(text);
    const reply =
      tool === "weekly" && review
        ? "Please enter your updated health details in the form. Don’t use earlier servings until you’ve reviewed the changes with your clinician."
        : tool === "weekly"
          ? mealReply(text, menu)
          : tool === "meals"
            ? "See the meal planner below."
            : tool === "booking"
              ? "Choose a doctor and review a time. Only the confirmation button sends a request."
              : tool === "manage"
                ? "Open Appointments to manage a visit or share a report."
                : languages.English.help;
    const response = await answer(reply);
    setEntries((prev) => [
      ...(review
        ? prev.filter(
            (entry) =>
              entry.speaker !== "Assistant" ||
              !(entry.original ?? entry.text).includes("· Example serving"),
          )
        : prev),
      { speaker: "You", text: original },
      response,
    ]);
    voiceRef.current?.speakReply(response.text, response.language ?? language);
    setMessage("");
  }

  async function send(value: string) {
    // Unlock the DOM <audio> element synchronously inside the Send click / Enter gesture!
    voiceRef.current?.unlock();
    if (isSubmitting || turn?.status === "urgent") return;
    const original = value.trim();
    if (bookingBusy || warning || blocked(original)) return;
    setLanguageError("");
    setIsSubmitting(true);
    try {
      let text = original;
      if (
        language !== "English" &&
        original &&
        !/^(yes|no|skip|mild|high)$/i.test(original)
      ) {
        try {
          text = await translate(original, "English");
          if (text.length > 600) throw Error();
        } catch {
          setLanguageError(
            "Couldn’t translate this message. Try again or switch to English.",
          );
          return;
        }
        if (blocked(text)) return;
      }
      await processMessage(text, original);
    } finally {
      setIsSubmitting(false);
    }
  }

  async function processMessage(text: string, original: string) {
    if (patient && text) {
      const tool = routeMessage(text, active, !!pending);
      if (tool === "urgent") {
        warn(true);
        return;
      }
      if (tool === "chat") {
        setSubmitError(null);
        setSuggestedTool(null);
        const sent: ChatEntry = { speaker: "You", text: original };
        setEntries((prev) => [...prev, sent]);
        setMessage("");
        const history = entries.slice(-6).map((e) => ({
          speaker: (e.speaker === "You" ? "user" : "sam") as "user" | "sam",
          text: (e.original ?? e.text).slice(0, 600),
        }));
        try {
          const wantHd = voiceRef.current?.getMode() === "hd";
          const res = await fetch("/api/sam", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              action: wantHd ? "chat_and_speak" : "chat",
              language,
              text: original,
              history,
            }),
          });
          if (!res.ok) throw Error();
          const data = (await res.json()) as {
            reply?: string;
            suggestedTool?: "symptoms" | "weekly" | "booking" | "reports" | "none";
            audioBase64?: string | null;
          };
          const replyText = data.reply?.trim() || smallTalkFallback(text);
          // Show text AND start voice on the exact same tick — zero gap!
          setEntries((prev) => [
            ...prev,
            {
              speaker: "Assistant",
              text: replyText,
              original: language === "English" ? replyText : text,
              language,
            },
          ]);
          voiceRef.current?.speakReply(
            replyText,
            language,
            data.audioBase64 ?? null,
          );
          if (data.suggestedTool && data.suggestedTool !== "none") {
            setSuggestedTool(data.suggestedTool);
          }
        } catch {
          const fallback = smallTalkFallback(text);
          const response = await answer(fallback);
          setEntries((prev) => [...prev, response]);
          voiceRef.current?.speakReply(
            response.text,
            response.language ?? language,
          );
        }
        return;
      }
      if (tool !== "symptoms") {
        setSuggestedTool(null);
        await switchTo(tool, text, original);
        return;
      }
      setSuggestedTool(null);
      setMenu(undefined);
      activate("symptoms");
    }
    clearResults();
    const confirm = !text;
    if (confirm && pending) return;
    if (
      confirm &&
      !selectedSymptoms.length &&
      !notes.trim() &&
      severity !== "urgent"
    ) {
      setSubmitError("Chat about a fictional example first.");
      return;
    }
    const sent: ChatEntry = {
      speaker: "You",
      text: original || "Run check with " + selectedSymptoms.join(", "),
    };
    setEntries([...entries, sent]);
    setMessage("");
    try {
      const response = await fetch("/api/agents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symptoms: selectedSymptoms,
          message: text,
          pending,
          severity,
          notes,
          attempts,
          confirm,
        }),
      });
      const next = await readTurn(response, (label) =>
        setSteps((previous) => [...previous, label]),
      );
      setTurn(next);
      setPending(next.pending ?? null);
      const evidence = next.result?.evidence;
      const reply = evidence
        ? "From the dataset on " +
          next.result?.references[0].disease +
          ":\n“" +
          evidence.excerpt +
          "”"
        : next.reply;
      if (next.status !== "urgent") {
        const response = await answer(reply);
        setEntries([...entries, sent, response]);
        voiceRef.current?.speakReply(
          response.text,
          response.language ?? language,
        );
      }
      setSelectedSymptoms(next.symptoms);
      setAttempts(next.attempts);
      setMessage("");
      if (next.check) onCheckCreated(next.check);
    } catch (error) {
      setEntries(entries);
      setMessage(original);
      setSubmitError(
        error instanceof Error ? error.message : "Analysis unavailable.",
      );
    }
  }

  const ready =
    !isSubmitting &&
    !message.trim() &&
    !pending &&
    !turn?.result &&
    (selectedSymptoms.length >= 2 || severity === "urgent");
  const progress = steps.at(-1) || "Checking your message…";

  return (
    <section className="chat-panel mx-auto w-full max-w-5xl rounded-3xl border border-slate-200 bg-white p-4 shadow-sm sm:p-8">
      {warning || turn?.status === "urgent" ? (
        <div
          role="alert"
          className="rounded-xl bg-red-50 p-5 text-sm text-red-800"
        >
          <strong>Urgent warning</strong>
          <p dir="auto" className="my-3">
            {warning || language !== "English"
              ? languages[language].warning
              : turn?.reply}
          </p>
          <button
            type="button"
            className="font-semibold underline"
            onClick={reset}
          >
            Start a new example
          </button>
        </div>
      ) : (
        <fieldset
          disabled={isSubmitting || bookingBusy}
          className="flex min-w-0 flex-col gap-3"
        >
          {languageError && <p role="alert">{languageError}</p>}
          <SymptomChat
            language={language}
            changeLanguage={(value) => {
              setLanguage(value);
              setLanguageError("");
            }}
            entries={entries}
            draft={message}
            pending={active === "symptoms" ? pending : null}
            busy={isSubmitting}
            active={active}
            choose={patient ? switchTo : undefined}
            progress={progress}
            reset={reset}
            onDraft={setMessage}
            onSend={send}
            voiceRef={voiceRef}
          >
            {suggestedTool && patient && (
              <div className="mb-3 flex flex-wrap items-center gap-2 rounded-xl border border-[#d6e4ff] bg-[#eff4ff]/80 px-3 py-2 text-xs text-[#0f2544]">
                <span className="font-medium">Helpful shortcut:</span>
                <button
                  type="button"
                  onClick={() => {
                    const target = suggestedTool;
                    setSuggestedTool(null);
                    if (target === "reports") {
                      patient.openReports();
                    } else {
                      void switchTo(target);
                    }
                  }}
                  className="rounded-lg bg-[#1246c8] px-3 py-1 font-semibold text-white transition hover:bg-[#0f3aa6]"
                >
                  {suggestedTool === "symptoms"
                    ? "Open Symptom Check"
                    : suggestedTool === "weekly"
                      ? "Open Personal Diet"
                      : suggestedTool === "booking"
                        ? "Open Appointments"
                        : "Open Reports"}
                </button>
              </div>
            )}
            {patient && active === "symptoms" && !entries.length && (
              <div className="flex justify-center gap-4 flex-wrap text-sm text-blue-700">
                <button onClick={patient.openReports}>
                  Scan a medical report ↗
                </button>
                <button onClick={patient.openHistory}>
                  Ask about my history ↗
                </button>
              </div>
            )}
            {patient && active === "meals" && (
              <>
                <button
                  type="button"
                  onClick={() => switchTo("weekly")}
                  className="rounded-xl bg-blue-50 p-3 text-left text-sm font-semibold text-blue-800"
                >
                  Create a 7-day food chart with portions →
                </button>
                <DietPanel session={diet} />
              </>
            )}
            {patient && active === "weekly" && (
              <WeeklyDiet
                key={reviewVersion}
                profile={patient.profile}
                onRows={setMenu}
              />
            )}
            {patient && active === "booking" && (
              <BookingAssistant
                checks={patient.checks}
                onBusy={lockBooking}
                openAppointments={patient.openAppointments}
              />
            )}
            {patient && active === "manage" && (
              <button
                type="button"
                onClick={patient.openAppointments}
                className="rounded-xl bg-blue-50 p-3 text-blue-800"
              >
                View appointments
              </button>
            )}
            {active === "symptoms" && (
              <>
                {turn?.result && <AgentResults turn={turn} />}
                {patient && turn?.check && (
                  <button
                    type="button"
                    className="rounded-xl bg-blue-50 p-3 text-blue-800"
                    onClick={() => switchTo("booking")}
                  >
                    Find a doctor
                  </button>
                )}
                {ready && (
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <p className="text-xs text-slate-600">
                      Confirmed checks and notes are saved to history.
                    </p>
                    <button
                      type="button"
                      onClick={() => send("")}
                      className="rounded-xl bg-[#1246c8] px-5 py-3 text-sm font-semibold text-white hover:bg-blue-800"
                    >
                      Confirm and run check
                    </button>
                  </div>
                )}
                <details
                  key={entries.length === 0 ? "start" : "chat"}
                  className="space-y-3"
                >
                  <summary className="cursor-pointer text-sm text-slate-600 hover:text-blue-700">
                    Edit symptoms
                    {selectedSymptoms.length > 0 &&
                      " (" + selectedSymptoms.length + ")"}{" "}
                    and notes
                  </summary>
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
                    <p className="text-xs font-semibold text-[#0f2544]">
                      Severity
                    </p>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {SEVERITY_OPTIONS.map((opt) => (
                        <button
                          key={opt.value}
                          type="button"
                          onClick={() => {
                            clearResults();
                            setSeverity(opt.value);
                          }}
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
                      maxLength={1000}
                      onChange={(e) => {
                        clearResults();
                        setNotes(e.target.value);
                      }}
                      placeholder="How long have you had these symptoms?"
                      className="w-full rounded-xl border border-[#dce5f7] bg-white p-3 text-sm text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
                    />
                  </div>
                </details>
                {submitError && (
                  <div
                    role="alert"
                    className="flex items-start gap-2 rounded-xl border border-[#f2b5a8] bg-[#fef1ee] px-3.5 py-2.5 text-xs text-[#a63421]"
                  >
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                    <span>{submitError}</span>
                  </div>
                )}
              </>
            )}
          </SymptomChat>
        </fieldset>
      )}
      <p className="mt-5 text-center text-xs leading-relaxed text-slate-500">
        Research demo only. For emergencies, call local emergency services.
      </p>
    </section>
  );
}
