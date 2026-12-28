"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  Ban,
  Check,
  CheckCircle2,
  ClipboardCopy,
  Droplets,
  HeartPulse,
  HelpCircle,
  Leaf,
  Minus,
  Phone,
  Plus,
  Printer,
  ShieldAlert,
  Stethoscope,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import {
  buildPreVisitBrief,
  computeRecoveryTrend,
  GENERAL_WELLNESS_PLAN,
  getCarePlanForCondition,
  getProfileCautions,
  type DailyCheckIn,
} from "@/lib/wellbeing";
import type { DashboardUser } from "./DashboardClient";
import type { SavedSymptomCheck } from "./SymptomCheckPanel";

interface WellbeingPanelProps {
  user: DashboardUser;
  checks: SavedSymptomCheck[];
  initialCondition?: string | null;
  onOpenDiet: () => void;
  onOpenDoctors: () => void;
  onOpenSymptomCheck: () => void;
}

function parseList(raw: string | null | undefined): string[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : [];
  } catch {
    return raw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }
}

function todayKey(): string {
  return new Date().toISOString().slice(0, 10);
}

const DEFAULT_HABITS = [
  { id: "hydrate", label: "Sip water / ORS steadily through the day" },
  { id: "rest", label: "Take scheduled rest & screen-free breaks" },
  { id: "meals", label: "Eat light, gentle home-cooked meals" },
  { id: "temp", label: "Log temperature or discomfort once today" },
  { id: "hygiene", label: "Wash hands & ventilate your room" },
];

export function WellbeingPanel({
  user,
  checks,
  initialCondition,
  onOpenDiet,
  onOpenDoctors,
  onOpenSymptomCheck,
}: WellbeingPanelProps) {
  const storageKey = `med_predict_wellbeing_v1_${user.id}`;
  const habitStorageKey = `med_predict_habits_v1_${user.id}_${todayKey()}`;

  const latestCheck = checks[0] ?? null;

  const conditionOptions = useMemo(() => {
    const unique = new Set<string>();
    if (initialCondition && initialCondition !== "Emergency Warning" && initialCondition !== "No match") {
      unique.add(initialCondition);
    }
    checks.forEach((c) => {
      if (
        c.topCondition &&
        c.topCondition !== "Emergency Warning" &&
        c.topCondition !== "No match"
      ) {
        unique.add(c.topCondition);
      }
    });
    return Array.from(unique);
  }, [checks, initialCondition]);

  const [selectedCondition, setSelectedCondition] = useState<string>(
    initialCondition && initialCondition !== "Emergency Warning"
      ? initialCondition
      : conditionOptions[0] ?? "GENERAL"
  );

  // Sync if user jumps here directly from a newly completed symptom check.
  useEffect(() => {
    if (
      initialCondition &&
      initialCondition !== "Emergency Warning" &&
      initialCondition !== "No match"
    ) {
      queueMicrotask(() => setSelectedCondition(initialCondition));
    }
  }, [initialCondition]);

  const plan = useMemo(
    () =>
      selectedCondition === "GENERAL"
        ? GENERAL_WELLNESS_PLAN
        : getCarePlanForCondition(selectedCondition),
    [selectedCondition]
  );

  const cautions = useMemo(
    () =>
      getProfileCautions(plan, {
        dateOfBirth: user.patientProfile?.dateOfBirth,
        preExistingConditions: parseList(user.patientProfile?.preExistingConditions),
        allergies: parseList(user.patientProfile?.allergies),
      }),
    [plan, user.patientProfile]
  );

  // Persisted daily check-ins (zero DB migration required, private to device)
  const [checkIns, setCheckIns] = useState<DailyCheckIn[]>([]);
  const [glassesToday, setGlassesToday] = useState<number>(0);
  const [completedHabits, setCompletedHabits] = useState<string[]>([]);
  const [hydrated, setHydrated] = useState(false);

  useEffect(() => {
    queueMicrotask(() => {
      try {
        const raw = localStorage.getItem(storageKey);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed)) setCheckIns(parsed);
        }
      } catch {}
      try {
        const rawHabits = localStorage.getItem(habitStorageKey);
        if (rawHabits) {
          const parsed = JSON.parse(rawHabits);
          if (typeof parsed.glasses === "number") setGlassesToday(parsed.glasses);
          if (Array.isArray(parsed.habits)) setCompletedHabits(parsed.habits);
        }
      } catch {}
      setHydrated(true);
    });
  }, [storageKey, habitStorageKey]);

  useEffect(() => {
    if (!hydrated) return;
    try {
      localStorage.setItem(storageKey, JSON.stringify(checkIns.slice(-30)));
    } catch {}
  }, [checkIns, storageKey, hydrated]);

  useEffect(() => {
    if (!hydrated) return;
    try {
      localStorage.setItem(
        habitStorageKey,
        JSON.stringify({ glasses: glassesToday, habits: completedHabits })
      );
    } catch {}
  }, [glassesToday, completedHabits, habitStorageKey, hydrated]);

  // Daily Check-in form state
  const [discomfort, setDiscomfort] = useState(3);
  const [energy, setEnergy] = useState(6);
  const [sleepHours, setSleepHours] = useState(7);
  const [temperatureF, setTemperatureF] = useState("");
  const [note, setNote] = useState("");
  const [savedNotice, setSavedNotice] = useState(false);
  const [copiedBrief, setCopiedBrief] = useState(false);

  const trend = useMemo(() => computeRecoveryTrend(checkIns), [checkIns]);
  const recentCheckIns = useMemo(() => checkIns.slice(-7), [checkIns]);

  function handleSaveCheckIn(e: FormEvent) {
    e.preventDefault();
    const entry: DailyCheckIn = {
      id: `${Date.now()}`,
      date: todayKey(),
      createdAt: new Date().toISOString(),
      discomfort,
      energy,
      hydrationGlasses: glassesToday,
      sleepHours,
      temperatureF: temperatureF.trim() || undefined,
      note: note.trim().slice(0, 240),
    };
    setCheckIns((prev) => [...prev, entry]);
    setNote("");
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2600);
  }

  function toggleHabit(id: string) {
    setCompletedHabits((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  }

  async function handleCopyBrief() {
    const text = buildPreVisitBrief({
      patientName: user.fullName,
      plan,
      latestSymptoms: latestCheck?.symptoms,
      latestSeverity: latestCheck?.severity,
      checkIns: recentCheckIns,
      cautions,
    });
    try {
      await navigator.clipboard.writeText(text);
      setCopiedBrief(true);
      setTimeout(() => setCopiedBrief(false), 2500);
    } catch {
      setCopiedBrief(false);
    }
  }

  const hydrationPct = Math.min(
    100,
    Math.round((glassesToday / Math.max(1, plan.hydrationGoalGlasses)) * 100)
  );

  return (
    <div className="space-y-5">
      {/* Header & Condition Switcher */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#eff4ff] px-2.5 py-0.5 text-[11px] font-semibold text-[#1246c8]">
              <HeartPulse className="h-3.5 w-3.5" />
              <span>Pre-Consultation Well-Being Plan</span>
            </div>
            <h2 className="text-xl font-bold tracking-tight text-[#0f2544]">
              {plan.title}
            </h2>
            <p className="max-w-2xl text-sm leading-relaxed text-slate-600">
              {plan.summary}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onOpenDiet}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#eff4ff] px-3.5 py-2 text-xs font-semibold text-[#1246c8] transition hover:bg-blue-100"
            >
              <Leaf className="h-3.5 w-3.5" />
              <span>Personal Diet</span>
            </button>
            <button
              type="button"
              onClick={onOpenDoctors}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#1246c8] px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-[#0f3aa6]"
            >
              <Stethoscope className="h-3.5 w-3.5" />
              <span>Find Specialist</span>
            </button>
          </div>
        </div>

        {/* Switch between latest checked conditions or general wellness */}
        <div className="mt-4 flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-3">
          <span className="mr-1 text-[11px] font-semibold text-slate-500">
            Care focus:
          </span>
          {conditionOptions.map((cond) => {
            const active = selectedCondition === cond;
            return (
              <button
                key={cond}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedCondition(cond)}
                className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                  active
                    ? "border-[#1246c8] bg-[#1246c8] text-white"
                    : "border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300"
                }`}
              >
                {cond}
              </button>
            );
          })}
          <button
            type="button"
            aria-pressed={selectedCondition === "GENERAL"}
            onClick={() => setSelectedCondition("GENERAL")}
            className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
              selectedCondition === "GENERAL"
                ? "border-[#1246c8] bg-[#1246c8] text-white"
                : "border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300"
            }`}
          >
            Daily Wellness
          </button>
          {conditionOptions.length === 0 && (
            <button
              type="button"
              onClick={onOpenSymptomCheck}
              className="ml-auto text-xs font-semibold text-[#1246c8] hover:underline"
            >
              Run a Symptom Check to personalize →
            </button>
          )}
        </div>
      </section>

      {/* Urgent Escalation Banner (Emergency Check OR Worsening Trend) */}
      {(latestCheck?.isEmergency || trend.status === "worsening") && (
        <section
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-red-200 bg-red-50/80 p-4 text-red-950"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
            <div className="space-y-0.5 text-xs leading-relaxed">
              <p className="text-sm font-bold">
                {latestCheck?.isEmergency
                  ? "Your latest check flagged urgent symptoms."
                  : "Symptoms appear to be worsening."}
              </p>
              <p className="text-red-900">
                {latestCheck?.isEmergency
                  ? latestCheck.emergencyReason ??
                    "Please seek emergency care immediately rather than waiting at home."
                  : trend.message}
              </p>
            </div>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-2">
            <a
              href="tel:911"
              className="inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-3 py-2 text-xs font-semibold text-white hover:bg-red-700"
            >
              <Phone className="h-3.5 w-3.5" />
              <span>Call 911</span>
            </a>
            <a
              href="tel:108"
              className="rounded-lg border border-red-300 bg-white px-3 py-2 text-xs font-semibold text-red-700 hover:bg-red-50"
            >
              India: 108
            </a>
          </div>
        </section>
      )}

      {/* Profile-Aware Safety Considerations */}
      {cautions.length > 0 && (
        <section className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 text-xs text-amber-950">
          <p className="flex items-center gap-1.5 font-semibold text-amber-900">
            <ShieldAlert className="h-4 w-4 text-amber-600" />
            <span>Personalized Profile Reminders</span>
          </p>
          <ul className="mt-2 list-disc space-y-1 pl-5 leading-relaxed">
            {cautions.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </section>
      )}

      {/* 4-Card "While You Wait" Guidance Grid */}
      <div className="grid gap-4 md:grid-cols-2">
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            <span>Do Right Now (Safe Home Care)</span>
          </h3>
          <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-700">
            {plan.doNow.map((tip) => (
              <li key={tip} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500" />
                <span>{tip}</span>
              </li>
            ))}
          </ul>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
            <Ban className="h-4 w-4 text-rose-600" />
            <span>What to Avoid</span>
          </h3>
          <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-700">
            {plan.avoid.map((tip) => (
              <li key={tip} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-rose-500" />
                <span>{tip}</span>
              </li>
            ))}
          </ul>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-start justify-between gap-2">
            <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
              <Leaf className="h-4 w-4 text-[#1246c8]" />
              <span>Eat &amp; Drink Today</span>
            </h3>
            <button
              type="button"
              onClick={onOpenDiet}
              className="text-[11px] font-semibold text-[#1246c8] hover:underline"
            >
              Open Diet Plan →
            </button>
          </div>
          <p className="mt-1 text-[11px] font-medium text-slate-500">
            Focus: {plan.dietFocus}
          </p>
          <ul className="mt-2.5 space-y-2 text-xs leading-relaxed text-slate-700">
            {plan.eatAndDrink.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#1246c8]" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </section>

        <section className="rounded-2xl border border-red-200/80 bg-white p-5 shadow-xs">
          <h3 className="flex items-center gap-2 text-sm font-bold text-red-900">
            <AlertTriangle className="h-4 w-4 text-red-600" />
            <span>Watch-For Warning Signs</span>
          </h3>
          <p className="mt-1 text-[11px] text-slate-500">
            Seek urgent care immediately (911 or India 108 / 112) if you notice:
          </p>
          <ul className="mt-2.5 space-y-2 text-xs leading-relaxed text-slate-700">
            {plan.redFlags.map((flag) => (
              <li key={flag} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-red-500" />
                <span>{flag}</span>
              </li>
            ))}
          </ul>
        </section>
      </div>

      {/* Hydration + Daily Check-In Journal */}
      <div className="grid gap-4 lg:grid-cols-[1fr_1.2fr]">
        {/* Hydration & Daily Comfort Habits */}
        <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div>
            <div className="flex items-center justify-between gap-2">
              <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
                <Droplets className="h-4 w-4 text-[#0ea5e9]" />
                <span>Today&apos;s Hydration</span>
              </h3>
              <span className="text-xs font-semibold text-[#1246c8]">
                {glassesToday} / {plan.hydrationGoalGlasses} glasses
              </span>
            </div>
            <div className="mt-2.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className="h-full rounded-full bg-[#1246c8] transition-all"
                style={{ width: `${hydrationPct}%` }}
              />
            </div>
            <div className="mt-3 flex items-center gap-2">
              <button
                type="button"
                aria-label="Remove one glass"
                onClick={() => setGlassesToday((g) => Math.max(0, g - 1))}
                className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 text-slate-700 hover:bg-slate-50"
              >
                <Minus className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setGlassesToday((g) => Math.min(20, g + 1))}
                className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-[#eff4ff] px-3 py-2 text-xs font-semibold text-[#1246c8] hover:bg-blue-100"
              >
                <Plus className="h-4 w-4" />
                <span>Log 1 glass (~250 ml)</span>
              </button>
            </div>
          </div>

          <div className="border-t border-slate-100 pt-4">
            <h4 className="text-xs font-bold text-[#0f2544]">
              Daily Comfort Checklist
            </h4>
            <ul className="mt-2.5 space-y-2">
              {DEFAULT_HABITS.map((habit) => {
                const done = completedHabits.includes(habit.id);
                return (
                  <li key={habit.id}>
                    <button
                      type="button"
                      onClick={() => toggleHabit(habit.id)}
                      className={`flex w-full items-center gap-2.5 rounded-xl border px-3 py-2 text-left text-xs transition ${
                        done
                          ? "border-emerald-200 bg-emerald-50/70 text-emerald-900"
                          : "border-slate-200 bg-slate-50/50 text-slate-700 hover:bg-slate-50"
                      }`}
                    >
                      <span
                        className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                          done
                            ? "border-emerald-600 bg-emerald-600 text-white"
                            : "border-slate-300 bg-white"
                        }`}
                      >
                        {done && <Check className="h-3 w-3" />}
                      </span>
                      <span className={done ? "line-through opacity-80" : ""}>
                        {habit.label}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        </section>

        {/* 30-Second Daily Check-In + 7-Day Trend */}
        <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
                <Activity className="h-4 w-4 text-[#1246c8]" />
                <span>30-Second Daily Check-In</span>
              </h3>
              <p className="text-[11px] text-slate-500">
                Saved privately on this device to track recovery trends.
              </p>
            </div>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                trend.status === "improving"
                  ? "bg-emerald-50 text-emerald-700"
                  : trend.status === "worsening"
                    ? "bg-red-50 text-red-700"
                    : "bg-slate-100 text-slate-600"
              }`}
            >
              {trend.status === "improving" && <TrendingDown className="h-3.5 w-3.5" />}
              {trend.status === "worsening" && <TrendingUp className="h-3.5 w-3.5" />}
              {trend.label}
            </span>
          </div>

          <form onSubmit={handleSaveCheckIn} className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="space-y-1 text-xs font-medium text-slate-700">
                <span className="flex justify-between">
                  <span>Discomfort level</span>
                  <strong className="text-[#1246c8]">{discomfort}/10</strong>
                </span>
                <input
                  type="range"
                  min={0}
                  max={10}
                  value={discomfort}
                  onChange={(e) => setDiscomfort(Number(e.target.value))}
                  className="w-full accent-[#1246c8]"
                />
              </label>

              <label className="space-y-1 text-xs font-medium text-slate-700">
                <span className="flex justify-between">
                  <span>Energy level</span>
                  <strong className="text-emerald-700">{energy}/10</strong>
                </span>
                <input
                  type="range"
                  min={0}
                  max={10}
                  value={energy}
                  onChange={(e) => setEnergy(Number(e.target.value))}
                  className="w-full accent-emerald-600"
                />
              </label>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <label className="space-y-1 text-xs font-medium text-slate-700">
                <span>Sleep (hours)</span>
                <input
                  type="number"
                  min={0}
                  max={18}
                  step={0.5}
                  value={sleepHours}
                  onChange={(e) => setSleepHours(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                />
              </label>
              <label className="space-y-1 text-xs font-medium text-slate-700">
                <span>Temperature °F (optional)</span>
                <input
                  type="text"
                  inputMode="decimal"
                  placeholder="e.g. 99.4"
                  value={temperatureF}
                  onChange={(e) => setTemperatureF(e.target.value)}
                  className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                />
              </label>
            </div>

            <label className="block space-y-1 text-xs font-medium text-slate-700">
              <span>Quick note (optional)</span>
              <input
                type="text"
                maxLength={240}
                placeholder="e.g. Better appetite today, mild headache in afternoon"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
              />
            </label>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="submit"
                className="rounded-xl bg-[#1246c8] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#0f3aa6]"
              >
                Save Check-In
              </button>
              {savedNotice && (
                <span className="text-xs font-medium text-emerald-700">
                  Saved to your recovery trend.
                </span>
              )}
            </div>
          </form>

          {/* Mini 7-Entry Trend Bars */}
          {recentCheckIns.length > 0 && (
            <div className="border-t border-slate-100 pt-3">
              <p className="mb-2 text-[11px] font-semibold text-slate-600">
                Discomfort Trend (lower is better)
              </p>
              <div className="grid grid-cols-7 items-end gap-1.5 rounded-xl bg-slate-50 p-3">
                {recentCheckIns.map((entry) => {
                  const height = Math.max(12, entry.discomfort * 7 + 8);
                  const tone =
                    entry.discomfort >= 7
                      ? "bg-red-500"
                      : entry.discomfort >= 4
                        ? "bg-amber-500"
                        : "bg-emerald-500";
                  return (
                    <div
                      key={entry.id}
                      className="flex flex-col items-center gap-1"
                      title={`${entry.date}: ${entry.discomfort}/10 discomfort, ${entry.energy}/10 energy`}
                    >
                      <span className="text-[10px] font-semibold text-slate-600">
                        {entry.discomfort}
                      </span>
                      <div
                        className={`w-full max-w-7 rounded-t-md ${tone}`}
                        style={{ height: `${height}px` }}
                      />
                      <span className="text-[9.5px] text-slate-400">
                        {entry.date.slice(5)}
                      </span>
                    </div>
                  );
                })}
              </div>
              <p className="mt-2 text-[11px] text-slate-600">{trend.message}</p>
            </div>
          )}
        </section>
      </div>

      {/* Doctor Visit Prep Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
              <HelpCircle className="h-4 w-4 text-[#1246c8]" />
              <span>Prepare for Your Doctor Visit</span>
            </h3>
            <p className="text-xs text-slate-500">
              Recommended specialty: <strong>{plan.specialistHint}</strong>
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleCopyBrief}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              {copiedBrief ? (
                <Check className="h-3.5 w-3.5 text-emerald-600" />
              ) : (
                <ClipboardCopy className="h-3.5 w-3.5" />
              )}
              <span>{copiedBrief ? "Copied!" : "Copy Pre-Visit Brief"}</span>
            </button>
            {latestCheck && (
              <Link
                href={`/reports/${latestCheck.id}/print`}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#eff4ff] px-3 py-1.5 text-xs font-semibold text-[#1246c8] hover:bg-blue-100"
              >
                <Printer className="h-3.5 w-3.5" />
                <span>Latest PDF Report</span>
              </Link>
            )}
          </div>
        </div>
        <ul className="mt-3 list-disc space-y-1.5 pl-5 text-xs leading-relaxed text-slate-700">
          {plan.doctorQuestions.map((q) => (
            <li key={q}>{q}</li>
          ))}
        </ul>
      </section>

      <p className="text-[11px] leading-relaxed text-slate-500">
        For educational and well-being support only. Med-Predict does not
        diagnose medical conditions or prescribe medications/dosages. Always
        consult a licensed doctor before starting, changing, or stopping any
        treatment.
      </p>
    </div>
  );
}
