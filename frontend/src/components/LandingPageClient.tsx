"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useMemo, useState } from "react";
import {
  ArrowRight,
  CalendarDays,
  CheckCircle2,
  ClipboardList,
  FileText,
  Lock,
  MapPin,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { BrandLogo } from "./BrandLogo";
import { DoctorAvatar } from "./DoctorsPanel";
import { AnimatedNumber } from "./motion/AnimatedNumber";
import { MotionReveal } from "./motion/MotionReveal";
import { DEMO_DOCTORS } from "@/lib/demo-doctors";

const ClinicalBackdrop3D = dynamic(
  () =>
    import("./motion/ClinicalBackdrop3D").then((m) => m.ClinicalBackdrop3D),
  { ssr: false }
);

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
  specialistId: string;
  note: string;
}

function getPreviewMatch(selected: DemoSymptom[]): PreviewResult {
  const has = (s: DemoSymptom) => selected.includes(s);
  if (has("Headache") && has("Nausea")) {
    return {
      condition: "Migraine",
      pct: 74,
      specialistId: "doc-neuro",
      note: "Rest in a quiet dark room, hydrate well, and note triggers before your visit.",
    };
  }
  if (has("Acidity") && (has("Nausea") || has("Fatigue"))) {
    return {
      condition: "GERD (Acid Reflux)",
      pct: 71,
      specialistId: "doc-gastro",
      note: "Smaller meals and avoiding lying down right after eating often help.",
    };
  }
  if (has("Fever") && has("Cough")) {
    return {
      condition: "Respiratory Infection",
      pct: 68,
      specialistId: "doc-pulmo",
      note: "Rest, warm fluids, and see a doctor promptly if breathing feels difficult.",
    };
  }
  if (has("Fever")) {
    return {
      condition: "Viral Fever",
      pct: 62,
      specialistId: "doc-id",
      note: "Track your temperature and stay hydrated; consult a doctor if fever persists.",
    };
  }
  if (has("Acidity")) {
    return {
      condition: "GERD (Acid Reflux)",
      pct: 66,
      specialistId: "doc-gastro",
      note: "Limit spicy or late-night meals and track which foods trigger discomfort.",
    };
  }
  if (has("Headache")) {
    return {
      condition: "Tension Headache",
      pct: 59,
      specialistId: "doc-neuro",
      note: "Check sleep, screen breaks, and water intake; see a doctor for sudden severe pain.",
    };
  }
  if (has("Cough")) {
    return {
      condition: "Common Cold",
      pct: 61,
      specialistId: "doc-gp",
      note: "Warm salt-water gargles, steam, and rest support recovery.",
    };
  }
  return {
    condition: "General Fatigue Check",
    pct: 48,
    specialistId: "doc-gp",
    note: "Select one or more symptoms above to see a live preview match.",
  };
}

const FEATURED_SPECIALISTS = DEMO_DOCTORS.filter((d) =>
  ["doc-cardio", "doc-neuro", "doc-pulmo", "doc-derm"].includes(d.id)
);

export function LandingPageClient() {
  const [picked, setPicked] = useState<DemoSymptom[]>(["Headache", "Nausea"]);

  const preview = useMemo(() => getPreviewMatch(picked), [picked]);
  const matchedDoctor = useMemo(
    () =>
      DEMO_DOCTORS.find((d) => d.id === preview.specialistId) ??
      DEMO_DOCTORS[DEMO_DOCTORS.length - 1],
    [preview.specialistId]
  );

  function toggleSymptom(sym: DemoSymptom) {
    setPicked((prev) =>
      prev.includes(sym) ? prev.filter((item) => item !== sym) : [...prev, sym]
    );
  }

  return (
    <div className="med-page-bg relative min-h-screen w-full overflow-x-clip">
      {/* Serene Three.js ambient background */}
      <ClinicalBackdrop3D subtle />

      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-white/60 bg-[#e2ebfc]/80 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
          <BrandLogo href="/" size="sm" />

          <nav
            aria-label="Landing navigation"
            className="hidden items-center gap-7 text-xs font-semibold text-[#3d4f69] md:flex"
          >
            <a href="#how-it-works" className="transition hover:text-[#1246c8]">
              How it works
            </a>
            <a href="#specialists" className="transition hover:text-[#1246c8]">
              Specialists
            </a>
            <a href="#security" className="transition hover:text-[#1246c8]">
              Privacy &amp; Safety
            </a>
          </nav>

          <div className="flex items-center gap-2.5">
            <Link
              href="/login"
              className="inline-flex h-9 items-center rounded-lg px-3.5 text-xs font-semibold text-[#0f2544] transition hover:bg-white/70 hover:text-[#1246c8]"
            >
              Sign in
            </Link>
            <Link
              href="/register"
              className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-[#1246c8] px-4 text-xs font-semibold text-white shadow-sm shadow-[#1246c8]/25 transition hover:bg-[#0e38a4]"
            >
              <span>Get started</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>
        </div>
      </header>

      <main className="relative z-10 mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
        {/* Hero */}
        <section className="grid grid-cols-1 items-center gap-10 pt-10 pb-14 lg:grid-cols-[1.08fr_0.92fr] lg:gap-12 lg:pt-16 lg:pb-20">
          <MotionReveal y={16} duration={0.6}>
            <h1 className="max-w-xl text-3xl leading-[1.15] font-bold tracking-tight text-[#0f2544] sm:text-5xl">
              Check symptoms clearly before you see a doctor.
            </h1>
            <p className="mt-4 max-w-lg text-[15px] leading-relaxed text-[#4a5d79]">
              Pick what you feel, see ranked possible causes with plain-language
              care notes, save printable visit summaries, and connect with
              specialists across Chennai.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Link
                href="/register"
                className="group inline-flex h-12 items-center gap-2 rounded-xl bg-[#1246c8] px-6 text-sm font-semibold text-white shadow-lg shadow-[#1246c8]/25 transition hover:bg-[#0e38a4]"
              >
                <span>Create free account</span>
                <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
              </Link>
              <Link
                href="/login"
                className="inline-flex h-12 items-center rounded-xl border border-[#c7d6f2] bg-white px-6 text-sm font-semibold text-[#0f2544] transition hover:border-[#1246c8]/50 hover:text-[#1246c8]"
              >
                Sign in
              </Link>
            </div>

            <div className="mt-6 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs font-medium text-[#4a5d79]">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-4 w-4 text-[#1e9e5a]" />
                Email OTP verification
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-4 w-4 text-[#1e9e5a]" />
                Printable PDF reports
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-4 w-4 text-[#1e9e5a]" />
                Chennai specialist map
              </span>
            </div>
          </MotionReveal>

          {/* Interactive Live Symptom Preview Card */}
          <MotionReveal y={18} delay={0.1} duration={0.6}>
            <div className="med-shell rounded-[24px] p-5 sm:p-6">
              <div className="flex items-center justify-between gap-2 border-b border-[#edf1f9] pb-3.5">
                <div>
                  <p className="text-sm font-bold text-[#0f2544]">
                    Try a quick preview
                  </p>
                  <p className="text-[11px] text-[#6c7d96]">
                    Tap symptoms below to see how matching works
                  </p>
                </div>
                <span className="rounded-md bg-[#eff4ff] px-2 py-0.5 text-[10px] font-semibold text-[#1246c8]">
                  Demo
                </span>
              </div>

              <div className="mt-4 flex flex-wrap gap-2">
                {DEMO_SYMPTOMS.map((sym) => {
                  const active = picked.includes(sym);
                  return (
                    <button
                      key={sym}
                      type="button"
                      onClick={() => toggleSymptom(sym)}
                      className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                        active
                          ? "bg-[#1246c8] text-white shadow-sm"
                          : "bg-[#eff4ff] text-[#2a3f5e] hover:bg-[#dce7fc] hover:text-[#1246c8]"
                      }`}
                    >
                      {sym}
                    </button>
                  );
                })}
              </div>

              <div className="med-card-tint mt-5 rounded-2xl p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#4a5d79]">
                    Sample top match
                  </span>
                  <span className="rounded-md bg-white px-2 py-0.5 text-xs font-bold text-[#1246c8]">
                    {preview.pct}%
                  </span>
                </div>
                <p className="mt-1 text-base font-bold text-[#0f2544]">
                  {preview.condition}
                </p>
                <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[#dce6f8]">
                  <div
                    className="h-full rounded-full bg-[#1246c8] transition-all duration-300"
                    style={{ width: `${preview.pct}%` }}
                  />
                </div>
                <p className="mt-3 text-[11.5px] leading-relaxed text-[#4a5d79]">
                  {preview.note}
                </p>

                <div className="mt-4 flex items-center justify-between gap-3 rounded-xl bg-white p-3 ring-1 ring-[#e2ebfc]">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <DoctorAvatar
                      src={matchedDoctor.photo}
                      name={matchedDoctor.name}
                      size="sm"
                    />
                    <div className="min-w-0">
                      <p className="truncate text-xs font-bold text-[#0f2544]">
                        {matchedDoctor.name}
                      </p>
                      <p className="truncate text-[10.5px] font-semibold text-[#1246c8]">
                        {matchedDoctor.specialty}
                      </p>
                    </div>
                  </div>
                  <Link
                    href="/register"
                    className="shrink-0 rounded-lg bg-[#1246c8] px-3 py-1.5 text-[10.5px] font-semibold text-white hover:bg-[#0e38a4]"
                  >
                    Full check
                  </Link>
                </div>
              </div>
            </div>
          </MotionReveal>
        </section>

        {/* Stats Strip */}
        <MotionReveal
          staggerSelector=".stat-tile"
          scroll
          y={12}
          className="grid grid-cols-2 gap-3 sm:gap-4 lg:grid-cols-4"
        >
          {[
            { value: 41, suffix: "", label: "Conditions covered" },
            { value: 131, suffix: "", label: "Symptom tokens" },
            { value: 11, suffix: "", label: "Chennai specialties" },
            { value: 6, suffix: "-digit", label: "Gmail OTP security" },
          ].map((stat) => (
            <div
              key={stat.label}
              className="stat-tile med-shell med-hover-lift rounded-2xl p-5 text-center"
            >
              <p className="text-2xl font-bold tracking-tight text-[#1246c8] sm:text-3xl">
                <AnimatedNumber value={stat.value} suffix={stat.suffix} />
              </p>
              <p className="mt-1 text-xs font-medium text-[#5a6b84]">
                {stat.label}
              </p>
            </div>
          ))}
        </MotionReveal>

        {/* How It Works */}
        <section id="how-it-works" className="py-16 lg:py-20">
          <div className="mx-auto max-w-xl text-center">
            <h2 className="text-2xl font-bold tracking-tight text-[#0f2544] sm:text-3xl">
              How it works
            </h2>
            <p className="mt-2 text-sm text-[#5a6b84]">
              Three simple steps from checking symptoms to preparing for a
              doctor visit.
            </p>
          </div>

          <MotionReveal
            staggerSelector=".step-card"
            scroll
            y={14}
            className="mt-10 grid grid-cols-1 gap-5 md:grid-cols-3"
          >
            {[
              {
                icon: Stethoscope,
                step: "Step 1",
                title: "Select symptoms",
                desc: "Choose symptoms, severity, and notes. Critical red flags are flagged immediately before normal checks run.",
              },
              {
                icon: ClipboardList,
                step: "Step 2",
                title: "Review clear guidance",
                desc: "See ranked possibilities alongside plain-language home care tips and questions to ask your doctor.",
              },
              {
                icon: CalendarDays,
                step: "Step 3",
                title: "Save or book a visit",
                desc: "Print a clean PDF summary for your appointment and locate matching specialists across Chennai.",
              },
            ].map(({ icon: Icon, step, title, desc }) => (
              <article
                key={title}
                className="step-card med-shell med-hover-lift rounded-2xl p-6"
              >
                <div className="med-icon-ring flex h-12 w-12 items-center justify-center rounded-full">
                  <Icon className="h-5 w-5" aria-hidden="true" />
                </div>
                <p className="mt-4 text-[11px] font-bold uppercase tracking-wide text-[#1246c8]">
                  {step}
                </p>
                <h3 className="mt-1 text-base font-bold text-[#0f2544]">
                  {title}
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[#5a6b84]">
                  {desc}
                </p>
              </article>
            ))}
          </MotionReveal>
        </section>

        {/* Featured Chennai Specialists */}
        <section id="specialists" className="pb-16 lg:pb-20">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-bold tracking-tight text-[#0f2544] sm:text-3xl">
                Chennai specialist directory
              </h2>
              <p className="mt-1.5 text-sm text-[#5a6b84]">
                Fictional demo profiles mapped to all 41 model conditions, with
                an interactive Leaflet map inside the dashboard.
              </p>
            </div>
            <Link
              href="/login"
              className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-white px-4 text-xs font-semibold text-[#1246c8] ring-1 ring-[#d7e3f9] transition hover:bg-[#eff4ff]"
            >
              <span>View all 11 &amp; map</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          <MotionReveal
            staggerSelector=".spec-preview"
            scroll
            y={14}
            className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4"
          >
            {FEATURED_SPECIALISTS.map((doc) => (
              <article
                key={doc.id}
                className="spec-preview med-shell med-hover-lift rounded-2xl p-5"
              >
                <div className="flex items-center gap-3">
                  <DoctorAvatar src={doc.photo} name={doc.name} size="sm" />
                  <div className="min-w-0">
                    <h3 className="truncate text-sm font-bold text-[#0f2544]">
                      {doc.name}
                    </h3>
                    <p className="truncate text-[11px] font-semibold text-[#1246c8]">
                      {doc.specialty}
                    </p>
                  </div>
                </div>
                <p className="mt-3 flex items-center gap-1.5 text-[11px] text-[#5a6b84]">
                  <MapPin className="h-3.5 w-3.5 shrink-0 text-[#1246c8]" />
                  <span className="truncate">{doc.area}</span>
                </p>
                <span className="mt-3 inline-block rounded bg-[#fde8c8] px-2 py-0.5 text-[10px] font-bold uppercase text-[#8f6007]">
                  Demo profile
                </span>
              </article>
            ))}
          </MotionReveal>
        </section>

        {/* Privacy & Safety */}
        <section id="security" className="pb-16 lg:pb-20">
          <div className="med-shell rounded-[28px] p-6 sm:p-10">
            <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
              {[
                {
                  icon: Lock,
                  title: "Protected accounts",
                  desc: "Email + password login with bcrypt hashing, 6-digit Gmail OTP activation, and HTTP-only signed session cookies.",
                },
                {
                  icon: ShieldCheck,
                  title: "Red-flag screening",
                  desc: "Urgent combinations like chest pain with shortness of breath trigger immediate emergency warnings instead of normal predictions.",
                },
                {
                  icon: FileText,
                  title: "Visit-ready summaries",
                  desc: "Export any saved check as a clean printable PDF summary containing your symptoms, profile context, and doctor questions.",
                },
              ].map(({ icon: Icon, title, desc }) => (
                <div key={title} className="flex flex-col gap-3">
                  <div className="med-icon-ring flex h-11 w-11 items-center justify-center rounded-full">
                    <Icon className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <h3 className="text-sm font-bold text-[#0f2544]">{title}</h3>
                  <p className="text-xs leading-relaxed text-[#5a6b84]">
                    {desc}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Bottom CTA */}
        <section className="pb-14">
          <div className="rounded-[28px] bg-[#1246c8] px-6 py-12 text-center text-white shadow-xl shadow-[#1246c8]/20 sm:px-10">
            <h2 className="text-2xl font-bold tracking-tight sm:text-3xl">
              Ready to try Med-Predict?
            </h2>
            <p className="mx-auto mt-2 max-w-md text-sm text-blue-100">
              Create your account, verify with a quick Gmail code, and start
              your first symptom check.
            </p>
            <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
              <Link
                href="/register"
                className="inline-flex h-11 items-center gap-2 rounded-xl bg-white px-6 text-sm font-semibold text-[#1246c8] transition hover:bg-[#eff4ff]"
              >
                <span>Create account</span>
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                href="/login"
                className="inline-flex h-11 items-center rounded-xl border border-white/35 px-6 text-sm font-semibold text-white transition hover:bg-white/10"
              >
                Sign in
              </Link>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="relative z-10 border-t border-[#cddaf3] bg-white/70">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-4 py-6 text-center text-xs text-[#5a6b84] sm:flex-row sm:px-6 sm:text-left lg:px-8">
          <p>
            <strong>Med-Predict</strong> · For informational use only. Always
            consult a licensed doctor for medical advice.
          </p>
          <div className="flex items-center gap-5 font-semibold text-[#3d4f69]">
            <Link href="/login" className="hover:text-[#1246c8]">
              Patient Sign In
            </Link>
            <Link href="/doctor/login" className="hover:text-[#1246c8]">
              Doctor Sign In
            </Link>
            <Link href="/register" className="hover:text-[#1246c8]">
              Sign Up
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
