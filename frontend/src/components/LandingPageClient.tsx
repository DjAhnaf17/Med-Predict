"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { useGSAP } from "@gsap/react";
import { animate } from "animejs";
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
import { DoctorAvatar } from "./DoctorsPanel";
import { RoleShowcaseSection } from "./landing/RoleShowcaseSection";
import { RxTamperDemoCard } from "./landing/RxTamperDemoCard";
import type { BioOrbMood } from "./motion/HeroBioOrb3D";
import { AnimatedNumber } from "./motion/AnimatedNumber";
import { MagneticButton } from "./motion/MagneticButton";
import { TiltCard } from "./motion/TiltCard";
import { DEMO_DOCTORS } from "@/lib/demo-doctors";

gsap.registerPlugin(useGSAP, ScrollTrigger);

const HeroBioOrb3D = dynamic(
  () => import("./motion/HeroBioOrb3D").then((m) => m.HeroBioOrb3D),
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
      note: "Smaller meals and staying upright after eating help ease discomfort.",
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
      note: "Limit spicy or late-night meals and track trigger foods.",
    };
  }
  if (has("Headache")) {
    return {
      condition: "Tension Headache",
      pct: 59,
      specialistId: "doc-neuro",
      note: "Check sleep, screen breaks, and water intake; seek urgent care for sudden severe pain.",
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
    condition: "General Check",
    pct: 48,
    specialistId: "doc-gp",
    note: "Tap one or more symptoms above to see a live match preview.",
  };
}

const FEATURED_SPECIALISTS = DEMO_DOCTORS.filter((d) =>
  ["doc-cardio", "doc-neuro", "doc-pulmo", "doc-derm"].includes(d.id)
);

const STEPS = [
  {
    icon: Stethoscope,
    step: "01",
    title: "Select symptoms",
    desc: "Pick symptoms, severity, and notes. Critical red flags are flagged immediately before normal predictions run.",
  },
  {
    icon: ClipboardList,
    step: "02",
    title: "Review clear guidance",
    desc: "View ranked possible conditions paired with plain-language home care tips and questions for your doctor.",
  },
  {
    icon: CalendarDays,
    step: "03",
    title: "Print or visit a specialist",
    desc: "Export a clean PDF summary and locate matching specialists across Chennai on an interactive map.",
  },
];

const GAUGE_RADIUS = 32;
const GAUGE_CIRC = 2 * Math.PI * GAUGE_RADIUS;

export function LandingPageClient() {
  const pageRef = useRef<HTMLDivElement | null>(null);
  const heroRef = useRef<HTMLElement | null>(null);
  const scrollProgressRef = useRef<number>(0);
  const accentLevelRef = useRef<BioOrbMood>("calm");
  const railFillRef = useRef<HTMLDivElement | null>(null);
  const gaugeArcRef = useRef<SVGCircleElement | null>(null);
  const ecgLineRef = useRef<SVGPathElement | null>(null);
  const logoPulseRef = useRef<SVGPathElement | null>(null);
  const stepLineRef = useRef<HTMLDivElement | null>(null);

  const [picked, setPicked] = useState<DemoSymptom[]>(["Headache", "Nausea"]);
  const [apiStatus, setApiStatus] = useState<"warming" | "ready" | "standby">(
    "warming"
  );

  // Sync 3D bio-core mood ref when symptom chips change (zero animation re-renders!)
  useEffect(() => {
    const hasRespiratoryTriad =
      picked.includes("Fever") &&
      picked.includes("Cough") &&
      picked.includes("Fatigue");
    if (picked.length >= 4 || hasRespiratoryTriad) {
      accentLevelRef.current = "urgent";
    } else if (picked.length >= 3 || picked.includes("Fever")) {
      accentLevelRef.current = "elevated";
    } else {
      accentLevelRef.current = "calm";
    }
  }, [picked]);

  // Silent Render backend pre-warm ping while visitor explores landing page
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

  // Anime.js: radial match gauge sweep on every symptom toggle
  useEffect(() => {
    const circle = gaugeArcRef.current;
    if (!circle) return;
    const targetOffset = GAUGE_CIRC * (1 - preview.pct / 100);
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      circle.style.strokeDashoffset = `${targetOffset}`;
      return;
    }
    const anim = animate(circle, {
      strokeDashoffset: targetOffset,
      duration: 620,
      ease: "outExpo",
    });
    return () => {
      anim.pause();
    };
  }, [preview.pct]);

  // Anime.js: continuous calm ECG heartbeat trace in logo & telemetry divider
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const anims: ReturnType<typeof animate>[] = [];

    if (logoPulseRef.current) {
      const len = logoPulseRef.current.getTotalLength();
      logoPulseRef.current.style.strokeDasharray = `${len}`;
      logoPulseRef.current.style.strokeDashoffset = `${len}`;
      anims.push(
        animate(logoPulseRef.current, {
          strokeDashoffset: [len, 0],
          duration: 1400,
          ease: "outCubic",
        })
      );
    }

    if (ecgLineRef.current) {
      const len = ecgLineRef.current.getTotalLength();
      ecgLineRef.current.style.strokeDasharray = `${len * 0.35} ${len * 0.65}`;
      anims.push(
        animate(ecgLineRef.current, {
          strokeDashoffset: [len, -len],
          duration: 4200,
          loop: true,
          ease: "linear",
        })
      );
    }

    return () => {
      anims.forEach((a) => a.pause());
    };
  }, []);

  // GSAP: hero entrance, shared scroll progress for 3D orb, scrubbed story timeline
  useGSAP(
    () => {
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

      // Masked hero entrance timeline
      const tl = gsap.timeline({ defaults: { ease: "power3.out" } });
      tl.from(".hero-eyebrow", { y: 12, opacity: 0, duration: 0.45 })
        .from(
          ".hero-line",
          {
            yPercent: 108,
            opacity: 0,
            duration: 0.68,
            stagger: 0.08,
            clearProps: "transform,opacity",
          },
          "-=0.22"
        )
        .from(
          ".hero-sub",
          { y: 14, opacity: 0, duration: 0.5, clearProps: "transform,opacity" },
          "-=0.35"
        )
        .from(
          ".hero-cta",
          {
            y: 12,
            opacity: 0,
            duration: 0.45,
            stagger: 0.07,
            clearProps: "transform,opacity",
          },
          "-=0.3"
        )
        .from(
          ".hero-widget",
          {
            y: 26,
            scale: 0.97,
            opacity: 0,
            duration: 0.72,
            clearProps: "transform,opacity",
          },
          "-=0.52"
        );

      // Shared ScrollTrigger progress driving HeroBioOrb3D cleanly (zero React re-renders!)
      if (heroRef.current) {
        ScrollTrigger.create({
          trigger: heroRef.current,
          start: "top top",
          end: "bottom top",
          scrub: true,
          onUpdate: (self) => {
            scrollProgressRef.current = self.progress;
          },
        });
      }

      // Page-wide right-edge scroll telemetry rail (GPU transform: scaleY)
      if (railFillRef.current) {
        gsap.fromTo(
          railFillRef.current,
          { scaleY: 0 },
          {
            scaleY: 1,
            ease: "none",
            scrollTrigger: {
              trigger: pageRef.current,
              start: "top top",
              end: "bottom bottom",
              scrub: 0.25,
            },
          }
        );
      }

      // Scrubbed vertical progress beam connecting How It Works steps
      if (stepLineRef.current) {
        gsap.fromTo(
          stepLineRef.current,
          { scaleY: 0 },
          {
            scaleY: 1,
            ease: "none",
            scrollTrigger: {
              trigger: "#how-it-works",
              start: "top 72%",
              end: "bottom 72%",
              scrub: 0.5,
            },
          }
        );
      }

      // Scroll reveals for section cards
      gsap.utils.toArray<HTMLElement>(".reveal-group").forEach((group) => {
        const items = group.querySelectorAll(".reveal-item");
        if (items.length === 0) return;
        gsap.from(items, {
          y: 20,
          opacity: 0,
          duration: 0.55,
          stagger: 0.07,
          ease: "power3.out",
          clearProps: "transform,opacity",
          scrollTrigger: {
            trigger: group,
            start: "top 86%",
            once: true,
          },
        });
      });
    },
    { scope: pageRef }
  );

  function toggleSymptom(sym: DemoSymptom) {
    setPicked((prev) =>
      prev.includes(sym) ? prev.filter((item) => item !== sym) : [...prev, sym]
    );
  }

  return (
    <div
      ref={pageRef}
      className="relative min-h-screen w-full overflow-x-clip bg-[#040916] text-slate-100 selection:bg-cyan-400/25 selection:text-cyan-50"
    >
      {/* Static architectural grid + radial bio-luminescent ambience */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0"
        style={{
          backgroundImage:
            "radial-gradient(ellipse 60% 45% at 72% 24%, rgba(34,211,238,0.13), transparent 65%), radial-gradient(ellipse 55% 45% at 18% 12%, rgba(37,99,235,0.22), transparent 65%), radial-gradient(ellipse 50% 40% at 50% 92%, rgba(20,184,166,0.12), transparent 65%)",
        }}
      />
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0 opacity-[0.35]"
        style={{
          backgroundImage:
            "linear-gradient(to right, rgba(148,163,184,0.08) 1px, transparent 1px), linear-gradient(to bottom, rgba(148,163,184,0.08) 1px, transparent 1px)",
          backgroundSize: "56px 56px",
          maskImage:
            "radial-gradient(ellipse 85% 70% at 50% 35%, #000 30%, transparent 100%)",
          WebkitMaskImage:
            "radial-gradient(ellipse 85% 70% at 50% 35%, #000 30%, transparent 100%)",
        }}
      />

      {/* Sticky Futuristic Glass Header */}
      <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#040916]/75 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
          <Link
            href="/"
            className="inline-flex items-center gap-2.5 focus:outline-none"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[#2563eb] to-[#0891b2] shadow-[0_0_24px_rgba(34,211,238,0.3)] ring-1 ring-white/25">
              <svg
                width="20"
                height="20"
                viewBox="0 0 32 32"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M13 5C13 3.9 13.9 3 15 3H17C18.1 3 19 3.9 19 5V13H27C28.1 13 29 13.9 29 15V17C29 18.1 28.1 19 27 19H19V27C19 28.1 18.1 29 17 29H15C13.9 29 13 28.1 13 27V19H5C3.9 19 3 18.1 3 17V15C3 13.9 3.9 13 5 13H13V5Z"
                  fill="rgba(255,255,255,0.16)"
                  stroke="rgba(255,255,255,0.9)"
                  strokeWidth="1.4"
                  strokeLinejoin="round"
                />
                <path
                  ref={logoPulseRef}
                  d="M6.5 16H11.5L13.8 11.5L16.5 20.5L18.8 14L20.6 16H25.5"
                  stroke="#99f6e4"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
            <span className="text-lg font-bold tracking-tight text-white">
              Med-<span className="text-cyan-300">Predict</span>
            </span>
          </Link>

          <nav
            aria-label="Primary navigation"
            className="hidden items-center gap-7 text-xs font-medium text-slate-300 md:flex"
          >
            <a href="#how-it-works" className="transition hover:text-cyan-300">
              How it works
            </a>
            <a href="#specialists" className="transition hover:text-cyan-300">
              Specialists
            </a>
            <a href="#security" className="transition hover:text-cyan-300">
              Security
            </a>
          </nav>

          <div className="flex items-center gap-2.5">
            <Link
              href="/login"
              className="inline-flex h-9 items-center rounded-lg px-3.5 text-xs font-medium text-slate-200 transition hover:bg-white/[0.06] hover:text-white"
            >
              Sign in
            </Link>
            <Link
              href="/register"
              className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-gradient-to-r from-[#1d4ed8] to-[#0891b2] px-4 text-xs font-semibold text-white ring-1 ring-white/20 transition hover:brightness-110"
            >
              <span>Get started</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>
        </div>
      </header>

      {/* Right-edge scroll telemetry rail (desktop only, GPU scaleY) */}
      <nav
        aria-label="Page sections"
        className="fixed right-4 top-1/2 z-40 hidden -translate-y-1/2 flex-col items-center gap-3 xl:flex"
      >
        <div className="relative h-28 w-[2px] overflow-hidden rounded-full bg-white/10">
          <div
            ref={railFillRef}
            className="h-full w-full origin-top bg-gradient-to-b from-cyan-400 via-blue-400 to-teal-300 will-change-transform"
          />
        </div>
        {[
          ["#hero", "Top"],
          ["#platform", "AI Workspace"],
          ["#verify-rx", "Verify Rx"],
          ["#how-it-works", "Workflow"],
          ["#specialists", "Specialists"],
          ["#security", "Security"],
        ].map(([href, label]) => (
          <a
            key={href}
            href={href}
            title={label}
            aria-label={`Jump to ${label}`}
            className="h-1.5 w-1.5 rounded-full bg-white/25 transition hover:scale-150 hover:bg-cyan-300"
          />
        ))}
      </nav>

      <main className="relative z-10 mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
        {/* HERO with 3D Holographic Bio-Core */}
        <section
          id="hero"
          ref={heroRef}
          className="relative grid min-h-[calc(100vh-4rem)] grid-cols-1 items-center gap-10 py-12 lg:grid-cols-[1.06fr_0.94fr] lg:gap-12 lg:py-16"
        >
          {/* Fixed-dimension 3D Bio-Core backdrop behind right column (CLS = 0) */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -top-6 right-[-14%] z-0 h-[520px] w-[520px] opacity-80 sm:h-[620px] sm:w-[620px] lg:right-[-8%]"
          >
            <HeroBioOrb3D
              scrollProgressRef={scrollProgressRef}
              accentLevelRef={accentLevelRef}
            />
          </div>

          {/* Left Copy Column */}
          <div className="relative z-10">
            <div className="hero-eyebrow mb-6 flex flex-wrap items-center gap-3">
              <span className="h-px w-8 bg-gradient-to-r from-cyan-400 to-transparent" />
              <span className="font-mono text-[11px] font-medium tracking-[0.16em] text-cyan-300 uppercase">
                Symptom Check · Chennai Directory
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 font-mono text-[10px] text-slate-300">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    apiStatus === "ready"
                      ? "bg-emerald-400"
                      : apiStatus === "warming"
                        ? "animate-pulse bg-cyan-400"
                        : "bg-amber-400"
                  }`}
                />
                {apiStatus === "ready"
                  ? "ML API Live"
                  : apiStatus === "warming"
                    ? "Waking API…"
                    : "Preview Ready"}
              </span>
            </div>

            <h1 className="max-w-xl text-[2.45rem] leading-[1.08] font-bold tracking-[-0.03em] text-white sm:text-5xl lg:text-[3.5rem]">
              <span className="block overflow-hidden">
                <span className="hero-line block">Check symptoms</span>
              </span>
              <span className="block overflow-hidden">
                <span className="hero-line block bg-gradient-to-r from-white via-cyan-200 to-teal-300 bg-clip-text text-transparent">
                  clearly before
                </span>
              </span>
              <span className="block overflow-hidden">
                <span className="hero-line block">your doctor visit.</span>
              </span>
            </h1>

            <p className="hero-sub mt-5 max-w-lg text-[15px] leading-relaxed text-slate-300/90">
              Select what you feel to view ranked possible causes, grounded home
              care notes, printable visit summaries, and matching specialists
              mapped across Chennai.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-3.5">
              <div className="hero-cta">
                <MagneticButton>
                  <Link
                    href="/register"
                    className="group inline-flex h-12 items-center gap-2.5 rounded-xl bg-gradient-to-r from-[#2563eb] via-[#1d4ed8] to-[#0891b2] px-6 text-sm font-semibold text-white ring-1 ring-cyan-300/40 transition hover:brightness-110"
                  >
                    <span>Start symptom check</span>
                    <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
                  </Link>
                </MagneticButton>
              </div>
              <div className="hero-cta">
                <Link
                  href="/login"
                  className="inline-flex h-12 items-center rounded-xl border border-white/15 bg-white/[0.04] px-6 text-sm font-medium text-slate-100 transition hover:border-cyan-300/40 hover:bg-white/[0.08]"
                >
                  Sign in
                </Link>
              </div>
            </div>

            <div className="hero-sub mt-8 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-teal-400" />
                Gmail OTP activation
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-teal-400" />
                Printable PDF summaries
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-teal-400" />
                Red-flag safety rules
              </span>
            </div>
          </div>

          {/* Right: 3D Tilt Interactive Live Symptom Preview */}
          <div className="hero-widget relative z-10">
            <TiltCard maxTilt={5}>
              <div className="relative rounded-3xl border border-white/[0.14] bg-[#081329]/75 p-5 shadow-[0_32px_80px_-24px_rgba(0,0,0,0.8)] backdrop-blur-md sm:p-6">
                {/* Subtle inner top gloss hairline */}
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-x-6 top-0 h-px bg-gradient-to-r from-transparent via-cyan-300/55 to-transparent"
                />

                <div className="flex items-center justify-between gap-2 border-b border-white/[0.08] pb-3.5">
                  <div>
                    <p className="text-sm font-semibold text-white">
                      Interactive preview
                    </p>
                    <p className="text-[11px] text-slate-400">
                      Tap symptoms to test the live match gauge
                    </p>
                  </div>
                  <span className="rounded-md border border-cyan-400/30 bg-cyan-400/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-cyan-300 uppercase">
                    Demo
                  </span>
                </div>

                {/* Clickable symptom chips */}
                <div className="mt-4 flex flex-wrap gap-2">
                  {DEMO_SYMPTOMS.map((sym) => {
                    const active = picked.includes(sym);
                    return (
                      <button
                        key={sym}
                        type="button"
                        onClick={() => toggleSymptom(sym)}
                        className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                          active
                            ? "border-cyan-400/60 bg-gradient-to-r from-blue-600/80 to-cyan-600/70 text-white"
                            : "border-white/[0.1] bg-white/[0.04] text-slate-300 hover:border-cyan-400/35 hover:text-white"
                        }`}
                      >
                        {sym}
                      </button>
                    );
                  })}
                </div>

                {/* Live Match + Anime.js SVG Radial Gauge */}
                <div className="mt-5 flex items-center justify-between gap-4 rounded-2xl border border-white/[0.09] bg-white/[0.04] p-4">
                  <div className="min-w-0">
                    <p className="font-mono text-[10px] tracking-[0.12em] text-cyan-300 uppercase">
                      Sample Match
                    </p>
                    <p className="mt-1 truncate text-lg font-bold text-white">
                      {preview.condition}
                    </p>
                    <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-300/85">
                      {preview.note}
                    </p>
                  </div>

                  {/* Animated SVG Radial Gauge */}
                  <div className="relative flex h-20 w-20 shrink-0 items-center justify-center">
                    <svg
                      width="80"
                      height="80"
                      viewBox="0 0 80 80"
                      className="-rotate-90"
                      aria-label={`Match score ${preview.pct}%`}
                    >
                      <circle
                        cx="40"
                        cy="40"
                        r={GAUGE_RADIUS}
                        fill="none"
                        stroke="rgba(148,163,184,0.18)"
                        strokeWidth="6"
                      />
                      <circle
                        ref={gaugeArcRef}
                        cx="40"
                        cy="40"
                        r={GAUGE_RADIUS}
                        fill="none"
                        stroke="url(#gaugeGrad)"
                        strokeWidth="6"
                        strokeLinecap="round"
                        strokeDasharray={GAUGE_CIRC}
                        strokeDashoffset={GAUGE_CIRC * (1 - preview.pct / 100)}
                      />
                      <defs>
                        <linearGradient
                          id="gaugeGrad"
                          x1="0%"
                          y1="0%"
                          x2="100%"
                          y2="100%"
                        >
                          <stop offset="0%" stopColor="#3b82f6" />
                          <stop offset="100%" stopColor="#22d3ee" />
                        </linearGradient>
                      </defs>
                    </svg>
                    <span className="absolute font-mono text-sm font-bold text-white tabular-nums">
                      {preview.pct}%
                    </span>
                  </div>
                </div>

                {/* Matching Chennai Specialist */}
                <div className="mt-3.5 flex items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#060f22]/90 p-3">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <DoctorAvatar
                      src={matchedDoctor.photo}
                      name={matchedDoctor.name}
                      size="sm"
                    />
                    <div className="min-w-0">
                      <p className="truncate text-xs font-semibold text-white">
                        {matchedDoctor.name}
                      </p>
                      <p className="truncate text-[10.5px] text-cyan-300">
                        {matchedDoctor.specialty}
                      </p>
                    </div>
                  </div>
                  <Link
                    href="/register"
                    className="shrink-0 rounded-lg border border-cyan-400/40 bg-cyan-400/10 px-3 py-1.5 text-[10.5px] font-semibold text-cyan-200 transition hover:bg-cyan-400/20"
                  >
                    Full check
                  </Link>
                </div>
              </div>
            </TiltCard>
          </div>
        </section>

        {/* Continuous Anime.js ECG Telemetry Divider */}
        <div className="py-2" aria-hidden="true">
          <svg
            viewBox="0 0 1200 44"
            className="h-9 w-full opacity-70"
            preserveAspectRatio="none"
          >
            <path
              d="M0 22 H460 L482 22 L494 8 L508 36 L520 14 L532 22 H1200"
              fill="none"
              stroke="rgba(148,163,184,0.16)"
              strokeWidth="1.2"
            />
            <path
              ref={ecgLineRef}
              d="M0 22 H460 L482 22 L494 8 L508 36 L520 14 L532 22 H1200"
              fill="none"
              stroke="#22d3ee"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>

        {/* Telemetry Metric Strip */}
        <section className="reveal-group grid grid-cols-2 gap-3.5 py-8 sm:gap-4 lg:grid-cols-4">
          {[
            { value: 41, suffix: "", label: "Conditions covered" },
            { value: 131, suffix: "", label: "Symptom tokens" },
            { value: 11, suffix: "", label: "Chennai specialties" },
            { value: 6, suffix: "-digit", label: "Gmail OTP security" },
          ].map((stat) => (
            <div
              key={stat.label}
              className="reveal-item rounded-2xl border border-white/[0.1] bg-white/[0.03] p-5 text-center transition hover:border-cyan-400/35"
            >
              <p className="font-mono text-2xl font-bold tracking-tight text-cyan-300 tabular-nums sm:text-3xl">
                <AnimatedNumber value={stat.value} suffix={stat.suffix} />
              </p>
              <p className="mt-1.5 text-xs text-slate-400">{stat.label}</p>
            </div>
          ))}
        </section>

        {/* Interactive Role Switcher Showcase: Patient / Doctor / Admin */}
        <RoleShowcaseSection />

        {/* Live Cryptographic Signed Prescription Tamper-Check Demo */}
        <RxTamperDemoCard />

        {/* Scrubbed ScrollTrigger Story: How It Works */}
        <section id="how-it-works" className="py-16 lg:py-24">
          <div className="max-w-xl">
            <p className="font-mono text-[11px] tracking-[0.16em] text-cyan-300 uppercase">
              Workflow
            </p>
            <h2 className="mt-2 text-3xl font-bold tracking-tight text-white sm:text-4xl">
              From symptoms to next steps.
            </h2>
            <p className="mt-3 text-sm text-slate-400">
              Three straightforward steps designed to keep every check clear,
              safe, and ready for a real doctor visit.
            </p>
          </div>

          <div className="reveal-group relative mt-12 pl-9 sm:pl-12">
            {/* Background hairline track */}
            <div
              aria-hidden="true"
              className="absolute top-2 bottom-2 left-3 w-px bg-white/10 sm:left-4"
            />
            {/* Scrubbed glowing beam */}
            <div
              ref={stepLineRef}
              aria-hidden="true"
              className="absolute top-2 bottom-2 left-3 w-[2px] origin-top bg-gradient-to-b from-blue-500 via-cyan-400 to-teal-300 sm:left-[15.5px]"
            />

            <div className="space-y-6">
              {STEPS.map(({ icon: Icon, step, title, desc }) => (
                <article
                  key={step}
                  className="reveal-item relative rounded-2xl border border-white/[0.1] bg-white/[0.03] p-6 transition hover:border-cyan-400/35"
                >
                  <span
                    aria-hidden="true"
                    className="absolute top-8 -left-[31px] flex h-3.5 w-3.5 items-center justify-center rounded-full border border-cyan-300 bg-[#040916] shadow-[0_0_12px_rgba(34,211,238,0.65)] sm:-left-[39px]"
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-cyan-300" />
                  </span>
                  <div className="flex flex-wrap items-start gap-4">
                    <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-cyan-400/25 bg-cyan-400/10 text-cyan-300">
                      <Icon className="h-5 w-5" aria-hidden="true" />
                    </div>
                    <div className="min-w-0 flex-1">
                      <p className="font-mono text-[11px] font-semibold text-cyan-300">
                        STEP {step}
                      </p>
                      <h3 className="mt-1 text-lg font-semibold text-white">
                        {title}
                      </h3>
                      <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-slate-400">
                        {desc}
                      </p>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* Featured Chennai Specialists (3D Tilt Cards) */}
        <section id="specialists" className="pb-16 lg:pb-24">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <p className="font-mono text-[11px] tracking-[0.16em] text-cyan-300 uppercase">
                Directory
              </p>
              <h2 className="mt-2 text-3xl font-bold tracking-tight text-white">
                Chennai specialists
              </h2>
              <p className="mt-1.5 text-sm text-slate-400">
                Fictional demo profiles mapped to all 41 model conditions, with
                an interactive map inside the app.
              </p>
            </div>
            <Link
              href="/login"
              className="inline-flex h-10 items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.04] px-4 text-xs font-semibold text-white transition hover:border-cyan-400/40 hover:bg-white/[0.08]"
            >
              <span>View all 11 &amp; map</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          <div className="reveal-group mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {FEATURED_SPECIALISTS.map((doc) => (
              <TiltCard key={doc.id} maxTilt={6} className="reveal-item">
                <article className="h-full rounded-2xl border border-white/[0.1] bg-[#081329]/75 p-5 transition hover:border-cyan-400/40">
                  <div className="flex items-center gap-3">
                    <DoctorAvatar src={doc.photo} name={doc.name} size="sm" />
                    <div className="min-w-0">
                      <h3 className="truncate text-sm font-semibold text-white">
                        {doc.name}
                      </h3>
                      <p className="truncate text-[11px] text-cyan-300">
                        {doc.specialty}
                      </p>
                    </div>
                  </div>
                  <p className="mt-4 flex items-center gap-1.5 text-[11.5px] text-slate-400">
                    <MapPin className="h-3.5 w-3.5 shrink-0 text-teal-400" />
                    <span className="truncate">{doc.area}</span>
                  </p>
                  <span className="mt-3 inline-block rounded border border-amber-300/25 bg-amber-400/10 px-2 py-0.5 font-mono text-[9.5px] font-semibold text-amber-200 uppercase">
                    Demo profile
                  </span>
                </article>
              </TiltCard>
            ))}
          </div>
        </section>

        {/* Privacy & Safety */}
        <section id="security" className="pb-16 lg:pb-24">
          <div className="reveal-group grid grid-cols-1 gap-5 rounded-3xl border border-white/[0.1] bg-white/[0.03] p-6 sm:p-10 md:grid-cols-3">
            {[
              {
                icon: Lock,
                title: "Verified accounts",
                desc: "Email and password login with bcrypt hashing, 6-digit Gmail OTP activation, and HTTP-only signed sessions.",
              },
              {
                icon: ShieldCheck,
                title: "Red-flag screening",
                desc: "Critical symptom pairs like chest pain with shortness of breath trigger urgent warnings instead of normal predictions.",
              },
              {
                icon: FileText,
                title: "Visit-ready summaries",
                desc: "Export any saved check as a clean printable PDF with your symptoms, profile context, and doctor questions.",
              },
            ].map(({ icon: Icon, title, desc }) => (
              <div key={title} className="reveal-item flex flex-col gap-3">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-400/25 bg-cyan-400/10 text-cyan-300">
                  <Icon className="h-5 w-5" aria-hidden="true" />
                </div>
                <h3 className="text-sm font-semibold text-white">{title}</h3>
                <p className="text-xs leading-relaxed text-slate-400">{desc}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Closing CTA */}
        <section className="pb-16">
          <div className="relative overflow-hidden rounded-3xl border border-cyan-400/25 bg-gradient-to-br from-[#0f2968] via-[#0b1c47] to-[#063847] px-6 py-12 text-center sm:px-10">
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-10 top-0 h-px bg-gradient-to-r from-transparent via-cyan-300/70 to-transparent"
            />
            <h2 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
              Ready to try Med-Predict?
            </h2>
            <p className="mx-auto mt-2.5 max-w-md text-sm text-slate-300">
              Create your account, verify with a quick Gmail code, and run your
              first symptom check.
            </p>
            <div className="mt-7 flex flex-wrap items-center justify-center gap-3.5">
              <MagneticButton>
                <Link
                  href="/register"
                  className="inline-flex h-11 items-center gap-2 rounded-xl bg-white px-6 text-sm font-semibold text-[#0b1c47] transition hover:bg-cyan-50"
                >
                  <span>Create account</span>
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </MagneticButton>
              <Link
                href="/login"
                className="inline-flex h-11 items-center rounded-xl border border-white/25 px-6 text-sm font-medium text-white transition hover:bg-white/10"
              >
                Sign in
              </Link>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="relative z-10 border-t border-white/[0.08] bg-[#040916]/90">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-4 py-6 text-center text-xs text-slate-400 sm:flex-row sm:px-6 sm:text-left lg:px-8">
          <p>
            <strong className="text-slate-200">Med-Predict</strong> · For
            informational use only. Always consult a licensed doctor for medical
            advice.
          </p>
          <div className="flex items-center gap-5 font-medium text-slate-300">
            <Link href="/login" className="hover:text-cyan-300">
              Patient Sign In
            </Link>
            <Link href="/doctor/login" className="hover:text-cyan-300">
              Doctor Sign In
            </Link>
            <Link href="/register" className="hover:text-cyan-300">
              Sign Up
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
