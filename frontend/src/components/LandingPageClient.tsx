"use client";

import dynamic from "next/dynamic";
import { HeartArt } from "./HeartArt";
import Image from "next/image";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { InstallButton } from "./InstallApp";
import { BrandLogo } from "./BrandLogo";
import { ArrowRight, ArrowDown, PhoneCall, Activity, ShieldCheck, Video, Stethoscope, Salad, ScanLine, CalendarDays, FolderHeart, Sparkles } from "lucide-react";
import { DoctorAvatar } from "./DoctorsPanel";
import { RoleShowcaseSection } from "./landing/RoleShowcaseSection";
import { RxTamperDemoCard } from "./landing/RxTamperDemoCard";
import { DEMO_DOCTORS } from "@/lib/demo-doctors";

const ChennaiMap3D = dynamic(
  () => import("./landing/ChennaiMap3D").then((m) => m.ChennaiMap3D),
  {
    ssr: false,
    loading: () => (
      <div className="mt-8 flex h-[480px] items-center justify-center rounded-2xl border border-slate-200 bg-slate-50 text-sm text-slate-500">
        Loading 3D Chennai specialist map…
      </div>
    ),
  }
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
      specialistId: "doc-neuro",
    };
  }
  if (has("Acidity")) {
    return {
      condition: "GERD (Acid Reflux)",
      pct: 74,
      note: "Avoid spicy or late meals and keep your head elevated while resting.",
      specialistId: "doc-gastro",
    };
  }
  if (has("Fever") && has("Cough")) {
    return {
      condition: "Viral URI / Flu",
      pct: 72,
      note: "Drink plenty of fluids, monitor temperature, and rest well.",
      specialistId: "doc-pulmo",
    };
  }
  if (has("Cough")) {
    return {
      condition: "Common Cold",
      pct: 66,
      note: "Warm fluids, steam inhalation, and rest help ease mild irritation.",
      specialistId: "doc-pulmo",
    };
  }
  if (has("Fever") || has("Fatigue")) {
    return {
      condition: "Viral Fever",
      pct: 61,
      note: "Monitor symptoms closely and consult a doctor if fever persists.",
      specialistId: "doc-gp",
    };
  }
  return {
    condition: "General Checkup",
    pct: selected.length > 0 ? 52 : 24,
    note: "Select two or more symptoms for a closer preview.",
    specialistId: "doc-gp",
  };
}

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
    // Allow enough time for a sleeping Render free container to finish waking up.
    const timer = setTimeout(() => ctrl.abort(), 65_000);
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
    <div className="landing min-h-screen text-slate-900">
      {/* Clean Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <BrandLogo size="lg"/>
          <nav
            aria-label="Primary"
            className="hidden items-center gap-7 text-sm font-medium text-slate-600 lg:flex"
          >
            <a href="#features" className="transition hover:text-[#0f2544]">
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

          <div className="entry-links">
            <Link href="/doctor/login">Doctor sign in</Link>
            <Link className="action" href="/login">Patient sign in <ArrowRight size={16}/></Link>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
        <section className="hero">
          <div className="hero-copy">
            <p className="eyebrow"><Activity className="pulse-icon" size={19}/>Personal health assistant</p>
            <h1>Your health.<br/><span>Understood<br/>better.</span></h1>
            <p>Explore symptoms, understand your reports and plan meals. When you’re ready, request a visit with a doctor.</p>
            <div className="flex flex-wrap gap-3">
              <Link href="/register" className="action">Get started <ArrowRight size={18}/></Link>
              <a href="#features" className="outline-action">Explore features <ArrowDown size={16}/></a>
            </div>
            <small><ShieldCheck size={16}/>Email verification · Research demo</small>
          </div>
          <HeartArt />
        </section>
        <section id="features" className="home-features">
          <p className="eyebrow">Care tools</p>
          <h2>What would you like to do?</h2>
          <div>
            {([
              [Stethoscope,"Explore symptoms","Describe what’s happening and review possible matches.","#preview"],
              [Salad,"Plan your meals","Build a seven-day menu with portions and shopping ideas.","#nutrition"],
              [ScanLine,"Read a lab report","Upload a report to explore terms and questions for your doctor.","#platform"],
              [CalendarDays,"Request a visit","Choose a published time and decide which report to share.","#how-it-works"],
              [Video,"Meet your doctor","Join a video consultation after your doctor accepts.","#how-it-works"],
              [FolderHeart,"Review your records","Find saved checks, prescriptions and health insights.","#privacy"]
            ] as const).map(([Icon,title,description,href])=><a key={title} href={href}><Icon size={25}/><h3>{title}</h3><p>{description}</p><ArrowRight size={16}/></a>)}
          </div>
        </section>
        <section id="preview" className="home-duo">
          <div>
            <p className="eyebrow"><Sparkles size={17}/>Interactive preview</p>
            <h2>Start with how you feel.</h2>
            <p>Pick a few example symptoms to try the interface. This demonstration uses preset examples. It does not assess your health.</p>
            <small role="status">{apiStatus==="ready"?"Analysis service available":apiStatus==="checking"?"Checking service availability…":"Offline preview"}</small>
          </div>
          {/* Interactive Symptom Preview Card */}
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3.5">
              <h2 className="text-sm font-semibold text-[#0f2544]">
                Try a symptom preview
              </h2>
              <span className="text-xs text-slate-500">Example only</span>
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

        <section className="home-duo nutrition" id="nutrition">
          <Image src="/images/meal-3.webp" width={416} height={416} alt="Illustrative plate of rice, vegetables and dal"/>
          <div><p className="eyebrow">Personal diet</p><h2>A week of meals, one day at a time.</h2>
          <p>Choose your cuisine and eating pattern. Review example portions, swap dishes and print your plan. Some diets require professional review.</p>
          <Link href="/login" className="action">Sign in to plan meals <ArrowRight size={16}/></Link></div>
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

        {/* Chennai Specialists 3D Map */}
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
                Explore all 11 fictional demo specialists and nearby Chennai
                neighborhoods on an interactive 3D map.
              </p>
            </div>
            <Link
              href="/login"
              className="text-sm font-medium text-[#1246c8] hover:underline"
            >
              Sign in to browse full directory
            </Link>
          </div>

          <ChennaiMap3D />

          {/* Emergency Services Notice (911 + India 108 / 112) */}
          <div
            role="note"
            aria-label="Emergency services notice"
            className="mt-6 flex flex-col items-start justify-between gap-4 rounded-2xl border border-red-200 bg-red-50 p-5 sm:flex-row sm:items-center"
          >
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-red-100 text-red-700">
                <PhoneCall className="h-5 w-5" aria-hidden="true" />
              </div>
              <div>
                <p className="text-sm font-semibold text-red-900">
                  Medical emergency? Call 911 immediately.
                </p>
                <p className="mt-0.5 text-xs leading-relaxed text-red-800">
                  For life-threatening symptoms, call{" "}
                  <strong>911</strong> (US/Canada) or{" "}
                  <strong>108 / 112</strong> (Chennai &amp; India). The clinic
                  numbers listed above are fictional demo numbers only.
                </p>
              </div>
            </div>
            <div className="flex shrink-0 flex-wrap gap-2">
              <a
                href="tel:911"
                className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-red-700 px-3.5 text-xs font-semibold text-white transition hover:bg-red-800"
              >
                <PhoneCall className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Call 911</span>
              </a>
              <a
                href="tel:108"
                className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-red-300 bg-white px-3.5 text-xs font-semibold text-red-800 transition hover:bg-red-100"
              >
                <span>India: 108</span>
              </a>
            </div>
          </div>
        </section>

        <section className="home-duo" id="privacy">
          <div><p className="eyebrow"><ShieldCheck size={18}/>Privacy and security</p>
          <h2>Choose what you share.</h2>
          <p>Sign in with a password and an email code. You can request a visit without attaching a report. Check the doctor’s name and the contents before sharing.</p></div>
          <div className="faq"><h2>Common questions</h2>
            {[
              ["Can the assistant diagnose a condition?","No. Model matches and explanations are for education. A licensed clinician can assess your symptoms."],
              ["When is an appointment confirmed?","After a verified doctor accepts your request. Example profiles in the demo directory do not receive requests."],
              ["How can I find my prescriptions?","Open Prescriptions in your dashboard and choose a consultation. Use the QR code on an issued PDF to verify it."],
              ["Can I use this for an emergency?","No. Call 911 (US/Canada) or 108 / 112 (India/Chennai) immediately. Do not wait for a chat reply or appointment."]
            ].map(([q,a])=><details key={q}><summary>{q}</summary><p>{a}</p></details>)}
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
          <div className="space-y-1">
            <p>
              Med-Predict · For informational use only. Consult a licensed
              doctor for medical advice.
            </p>
            <p>
              Developed by{" "}
              <a
                href="https://anxff-xo.vercel.app/"
                target="_blank"
                rel="noopener noreferrer"
                className="font-semibold text-[#0f2544] underline decoration-slate-300 underline-offset-2 transition hover:text-[#1246c8] hover:decoration-[#1246c8]"
              >
                anxff.xo
              </a>
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <InstallButton />
            <a
              href="tel:911"
              className="font-medium text-red-700 hover:underline"
            >
              Emergency: 911
            </a>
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
