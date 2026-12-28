"use client";

import Image from "next/image";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { ArrowRight, MapPin } from "lucide-react";
import { DoctorAvatar } from "./DoctorsPanel";
import { RoleShowcaseSection } from "./landing/RoleShowcaseSection";
import { RxTamperDemoCard } from "./landing/RxTamperDemoCard";
import { DEMO_DOCTORS } from "@/lib/demo-doctors";

const DEMO_SYMPTOMS = [
  "Headache",
  "Nausea",
  "Acidity",
  "Fever",
  "Cough",
  "Fatigue",
] as const;

type DemoSymptom = (typeof DEMO_SYMPTOMS)[number];

interface PreviewResult {
  condition: string;
  pct: number;
  note: string;
  specialistId: string;
}

function getPreviewMatch(selected: DemoSymptom[]): PreviewResult {
  const has = (s: DemoSymptom) => selected.includes(s);

  if (has("Headache") && has("Nausea")) {
    return {
      condition: "Migraine",
      pct: 78,
      note: "Rest in a quiet, dark room, stay hydrated, and track triggers.",
      specialistId: "doc-neuro-01",
    };
  }
  if (has("Acidity")) {
    return {
      condition: "GERD (Acid Reflux)",
      pct: 74,
      note: "Avoid spicy or late meals and keep your head elevated while resting.",
      specialistId: "doc-gastro-01",
    };
  }
  if (has("Fever") && has("Cough")) {
    return {
      condition: "Viral URI / Flu",
      pct: 72,
      note: "Drink plenty of fluids, monitor temperature, and rest well.",
      specialistId: "doc-pulmo-01",
    };
  }
  if (has("Cough")) {
    return {
      condition: "Common Cold",
      pct: 66,
      note: "Warm fluids, steam inhalation, and rest help ease mild irritation.",
      specialistId: "doc-pulmo-01",
    };
  }
  if (has("Fever") || has("Fatigue")) {
    return {
      condition: "Viral Fever",
      pct: 61,
      note: "Monitor symptoms closely and consult a doctor if fever persists.",
      specialistId: "doc-gp-01",
    };
  }
  return {
    condition: "General Checkup",
    pct: selected.length > 0 ? 52 : 24,
    note: "Select two or more symptoms for a closer preview.",
    specialistId: "doc-gp-01",
  };
}

const FEATURED_DOCTOR_IDS = [
  "doc-cardio-01",
  "doc-neuro-01",
  "doc-pulmo-01",
  "doc-gp-01",
];

const FEATURED_DOCTORS = DEMO_DOCTORS.filter((d) =>
  FEATURED_DOCTOR_IDS.includes(d.id)
);

const STEPS = [
  {
    step: "1",
    title: "Select symptoms or consult online",
    desc: "Choose what you are experiencing from 131 symptom terms, chat naturally, or prepare for a video visit from home.",
    image: "/images/landing-telehealth.jpg",
    alt: "Patient on a calm telehealth video consultation with a doctor at home",
  },
  {
    step: "2",
    title: "Review likely matches & reports",
    desc: "Read ranked estimates, red-flag warnings, plain-English lab summaries, and printable PDF reports.",
    image: "/images/landing-report.jpg",
    alt: "Medical summary folder, stethoscope, and pen on a sunlit oak desk",
  },
  {
    step: "3",
    title: "Visit a matched specialist",
    desc: "Find demo specialists across Chennai on an interactive map, book slots, or verify prescriptions by QR code.",
    image: "/images/landing-clinic.jpg",
    alt: "Bright modern outpatient clinic reception and waiting lounge",
  },
];

export function LandingPageClient() {
  const [picked, setPicked] = useState<DemoSymptom[]>(["Headache", "Nausea"]);
  const [apiStatus, setApiStatus] = useState<"checking" | "ready" | "standby">(
    "checking"
  );

  // Quietly wake the Render backend when someone visits the home page.
  useEffect(() => {
    const base =
      process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ||
      "https://med-predict-asit.onrender.com";
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 8000);
    fetch(`${base}/health`, { signal: ctrl.signal, cache: "no-store" })
      .then((res) => setApiStatus(res.ok ? "ready" : "standby"))
      .catch(() => setApiStatus("standby"))
      .finally(() => clearTimeout(timer));
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, []);

  const preview = useMemo(() => getPreviewMatch(picked), [picked]);
  const matchedDoctor = useMemo(
    () =>
      DEMO_DOCTORS.find((d) => d.id === preview.specialistId) ??
      DEMO_DOCTORS[DEMO_DOCTORS.length - 1],
    [preview.specialistId]
  );

  function toggleSymptom(symptom: DemoSymptom) {
    setPicked((prev) =>
      prev.includes(symptom)
        ? prev.filter((s) => s !== symptom)
        : [...prev, symptom]
    );
  }

  return (
    <div className="min-h-screen bg-[#f8fafc] text-slate-900">
      {/* Clean Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <Link
            href="/"
            className="inline-flex items-center gap-2.5 text-base font-bold tracking-tight text-[#0f2544]"
          >
            <Image
              src="/med-predict-logo.jpg"
              alt="Med-Predict"
              width={32}
              height={32}
              className="h-8 w-8 rounded-lg object-cover"
            />
            <span>Med-Predict</span>
          </Link>

          <nav
            aria-label="Primary"
            className="hidden items-center gap-7 text-sm text-slate-600 md:flex"
          >
            <a href="#platform" className="transition hover:text-[#0f2544]">
              Features
            </a>
            <a href="#verify-rx" className="transition hover:text-[#0f2544]">
              Verify Rx
            </a>
            <a href="#how-it-works" className="transition hover:text-[#0f2544]">
              How it works
            </a>
            <a href="#specialists" className="transition hover:text-[#0f2544]">
              Specialists
            </a>
          </nav>

          <div className="flex items-center gap-2.5">
            <Link
              href="/login"
              className="px-3 py-2 text-sm font-medium text-slate-700 transition hover:text-[#0f2544]"
            >
              Sign in
            </Link>
            <Link
              href="/register"
              className="inline-flex h-9 items-center rounded-lg bg-[#1246c8] px-4 text-sm font-medium text-white transition hover:bg-[#0e38a4]"
            >
              Create account
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
        {/* Hero Section */}
        <section className="grid grid-cols-1 items-center gap-12 py-14 lg:grid-cols-[1.08fr_0.92fr] lg:py-20">
          <div className="space-y-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-600">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  apiStatus === "ready"
                    ? "bg-emerald-500"
                    : apiStatus === "checking"
                      ? "bg-slate-400"
                      : "bg-amber-500"
                }`}
              />
              <span>
                {apiStatus === "ready"
                  ? "Prediction API ready"
                  : apiStatus === "checking"
                    ? "Connecting to prediction API…"
                    : "Interactive demo preview"}
              </span>
            </div>

            <h1 className="max-w-xl text-4xl leading-[1.12] font-semibold tracking-tight text-[#0f2544] sm:text-5xl">
              Check symptoms clearly before your doctor visit.
            </h1>

            <p className="max-w-lg text-base leading-relaxed text-slate-600">
              Review ranked possible conditions across 41 diseases, save or
              email clean PDF reports, verify prescriptions with QR codes, and
              find Chennai demo specialists on a map.
            </p>

            <div className="flex flex-wrap items-center gap-3">
              <Link
                href="/register"
                className="inline-flex h-11 items-center gap-2 rounded-lg bg-[#1246c8] px-5 text-sm font-medium text-white transition hover:bg-[#0e38a4]"
              >
                <span>Create free account</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Link>
              <Link
                href="/doctor/login"
                className="inline-flex h-11 items-center rounded-lg border border-slate-300 bg-white px-5 text-sm font-medium text-slate-800 transition hover:bg-slate-50"
              >
                Doctor sign in
              </Link>
            </div>

            <p className="text-xs text-slate-500">
              Email verification required · Password + one-time code sign-in ·
              Academic demo only
            </p>
          </div>

          {/* Interactive Symptom Preview Card */}
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3.5">
              <h2 className="text-sm font-semibold text-[#0f2544]">
                Try a symptom preview
              </h2>
              <span className="text-[11px] text-slate-500">Sample logic</span>
            </div>

            <div className="mt-4 flex flex-wrap gap-2">
              {DEMO_SYMPTOMS.map((symptom) => {
                const active = picked.includes(symptom);
                return (
                  <button
                    key={symptom}
                    type="button"
                    aria-pressed={active}
                    onClick={() => toggleSymptom(symptom)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? "border-[#1246c8] bg-[#1246c8] text-white"
                        : "border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300 hover:bg-white"
                    }`}
                  >
                    {symptom}
                  </button>
                );
              })}
            </div>

            <div className="mt-5 space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-4">
              <div className="flex items-baseline justify-between gap-2">
                <p className="text-base font-semibold text-[#0f2544]">
                  {preview.condition}
                </p>
                <span className="font-mono text-sm font-semibold text-[#1246c8]">
                  {preview.pct}%
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full rounded-full bg-[#1246c8] transition-all duration-300"
                  style={{ width: `${preview.pct}%` }}
                />
              </div>
              <p className="text-xs leading-relaxed text-slate-600">
                {preview.note}
              </p>
            </div>

            <div className="mt-4 flex items-center justify-between gap-3 rounded-xl border border-slate-200 p-3">
              <div className="flex min-w-0 items-center gap-3">
                <DoctorAvatar
                  src={matchedDoctor.photo}
                  name={matchedDoctor.name}
                  size="sm"
                />
                <div className="min-w-0">
                  <p className="truncate text-xs font-semibold text-[#0f2544]">
                    {matchedDoctor.name}
                  </p>
                  <p className="truncate text-[11px] text-slate-500">
                    {matchedDoctor.specialty} · {matchedDoctor.area}
                  </p>
                </div>
              </div>
              <span className="shrink-0 rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                Demo
              </span>
            </div>
          </div>
        </section>

        {/* Quiet Facts Row */}
        <section className="grid grid-cols-2 gap-6 border-t border-slate-200 py-10 lg:grid-cols-4">
          {[
            { value: "41", label: "Conditions covered" },
            { value: "131", label: "Symptom terms" },
            { value: "11", label: "Chennai demo specialists" },
            { value: "SHA-256", label: "Signed Rx verification" },
          ].map((item) => (
            <div key={item.label}>
              <p className="font-mono text-2xl font-semibold text-[#0f2544]">
                {item.value}
              </p>
              <p className="mt-1 text-xs text-slate-600">{item.label}</p>
            </div>
          ))}
        </section>

        {/* Interactive Role Showcase */}
        <RoleShowcaseSection />

        {/* Signed Prescription Verification Demo */}
        <RxTamperDemoCard />

        {/* How It Works */}
        <section
          id="how-it-works"
          className="border-t border-slate-200 py-16 lg:py-20"
        >
          <h2 className="text-2xl font-semibold tracking-tight text-[#0f2544] sm:text-3xl">
            How it works
          </h2>
          <div className="mt-8 grid gap-6 md:grid-cols-3">
            {STEPS.map((item) => (
              <article
                key={item.step}
                className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs transition hover:border-slate-300"
              >
                <div className="relative aspect-[16/10] w-full overflow-hidden bg-slate-100">
                  <Image
                    src={item.image}
                    alt={item.alt}
                    fill
                    sizes="(min-width: 768px) 33vw, 100vw"
                    className="object-cover transition-transform duration-500 hover:scale-[1.03]"
                  />
                </div>
                <div className="p-5">
                  <p className="font-mono text-xs font-semibold text-[#1246c8]">
                    Step {item.step}
                  </p>
                  <h3 className="mt-1.5 text-base font-semibold text-[#0f2544]">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
                    {item.desc}
                  </p>
                </div>
              </article>
            ))}
          </div>
        </section>

        {/* Chennai Specialists */}
        <section
          id="specialists"
          className="border-t border-slate-200 py-16 lg:py-20"
        >
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold tracking-tight text-[#0f2544] sm:text-3xl">
                Chennai specialist directory
              </h2>
              <p className="mt-2 text-sm text-slate-600">
                Sample clinician profiles mapped across Chennai neighborhoods
                for academic demonstration.
              </p>
            </div>
            <Link
              href="/login"
              className="text-sm font-medium text-[#1246c8] hover:underline"
            >
              View all 11 specialists
            </Link>
          </div>

          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {FEATURED_DOCTORS.map((doc) => (
              <div
                key={doc.id}
                className="rounded-xl border border-slate-200 bg-white p-4"
              >
                <div className="flex items-center gap-3">
                  <DoctorAvatar
                    src={doc.photo}
                    name={doc.name}
                    size="sm"
                  />
                  <div className="min-w-0">
                    <h3 className="truncate text-sm font-semibold text-[#0f2544]">
                      {doc.name}
                    </h3>
                    <p className="truncate text-xs text-slate-600">
                      {doc.specialty}
                    </p>
                  </div>
                </div>
                <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-500">
                  <span className="inline-flex items-center gap-1 truncate">
                    <MapPin className="h-3.5 w-3.5 shrink-0" />
                    {doc.area}
                  </span>
                  <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                    Demo
                  </span>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Bottom CTA */}
        <section className="border-t border-slate-200 py-14 lg:py-16">
          <div className="flex flex-col items-start justify-between gap-6 rounded-2xl border border-slate-200 bg-white p-8 sm:flex-row sm:items-center">
            <div>
              <h2 className="text-xl font-semibold text-[#0f2544]">
                Ready to run a symptom check?
              </h2>
              <p className="mt-1 text-sm text-slate-600">
                Create an account, activate it from your email, and explore the
                dashboard.
              </p>
            </div>
            <div className="flex flex-wrap gap-3">
              <Link
                href="/register"
                className="inline-flex h-10 items-center rounded-lg bg-[#1246c8] px-4 text-sm font-medium text-white transition hover:bg-[#0e38a4]"
              >
                Create account
              </Link>
              <Link
                href="/login"
                className="inline-flex h-10 items-center rounded-lg border border-slate-300 bg-white px-4 text-sm font-medium text-slate-800 transition hover:bg-slate-50"
              >
                Sign in
              </Link>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white py-8">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <p>
            Med-Predict · For informational use only; always consult a licensed
            doctor for medical advice.
          </p>
          <div className="flex items-center gap-4">
            <Link href="/verify-prescription" className="hover:text-[#0f2544]">
              Verify Rx
            </Link>
            <Link href="/doctor/login" className="hover:text-[#0f2544]">
              Doctor Portal
            </Link>
            <Link href="/login" className="hover:text-[#0f2544]">
              Sign in
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
