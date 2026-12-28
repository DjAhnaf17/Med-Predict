"use client";

import { useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  ClipboardCheck,
  MapPin,
  ScanLine,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  UserRound,
} from "lucide-react";
import { TiltCard } from "../motion/TiltCard";

type RoleKey = "patient" | "doctor" | "admin";

const LAB_SAMPLES = [
  {
    id: "cbc",
    label: "Sample CBC Panel",
    summary:
      "Hemoglobin is slightly below the reference range while white blood cells and platelets look normal. Worth discussing iron intake and a repeat check.",
    markers: [
      { name: "Hemoglobin", value: "10.8 g/dL", range: "12.0–15.5", status: "Low", pct: 34, color: "bg-amber-400" },
      { name: "WBC Count", value: "6.4 ×10³/µL", range: "4.0–11.0", status: "Normal", pct: 56, color: "bg-emerald-400" },
      { name: "Platelets", value: "248 ×10³/µL", range: "150–400", status: "Normal", pct: 62, color: "bg-emerald-400" },
    ],
    questions: [
      "Could low iron or vitamin B12 explain the hemoglobin reading?",
      "Should I repeat the CBC in 6–8 weeks?",
    ],
  },
  {
    id: "metabolic",
    label: "HbA1c & Lipid Panel",
    summary:
      "HbA1c sits in the borderline pre-diabetes window and LDL cholesterol is elevated. Diet adjustments and routine follow-up are commonly discussed.",
    markers: [
      { name: "HbA1c", value: "6.1 %", range: "4.0–5.6", status: "High", pct: 76, color: "bg-orange-400" },
      { name: "LDL Cholesterol", value: "148 mg/dL", range: "< 100", status: "High", pct: 84, color: "bg-rose-400" },
      { name: "HDL Cholesterol", value: "54 mg/dL", range: "> 40", status: "Normal", pct: 64, color: "bg-emerald-400" },
    ],
    questions: [
      "What dietary changes help lower HbA1c first?",
      "Do I need a fasting lipid retest in 3 months?",
    ],
  },
];

const COPILOT_PRESETS = [
  {
    id: "spike",
    prompt: "Which conditions spiked in Chennai (14d)?",
    answer:
      "Demo projection shows respiratory and viral clusters leading T. Nagar and Velachery over the last 14 days, with low-acuity fever making up most intake traffic.",
    bars: [
      { label: "Viral Fever", val: 38 },
      { label: "Migraine", val: 22 },
      { label: "Allergy", val: 19 },
      { label: "GERD", val: 11 },
    ],
  },
  {
    id: "ops",
    prompt: "Doctor credential & Rx status summary",
    answer:
      "All active verification queues are monitored with zero PII sent to Gemini. Revoked prescriptions flip immediately on public QR scans and log to the audit trail.",
    bars: [
      { label: "Verified Doctors", val: 92 },
      { label: "Signed Rx PDFs", val: 100 },
      { label: "Email Delivered", val: 96 },
      { label: "Audit Coverage", val: 100 },
    ],
  },
];

const RADAR_NODES = [
  { area: "T. Nagar", x: 118, y: 88, level: "surge" },
  { area: "Anna Nagar", x: 84, y: 52, level: "watch" },
  { area: "Velachery", x: 132, y: 132, level: "watch" },
  { area: "Adyar", x: 158, y: 112, level: "normal" },
  { area: "Porur", x: 48, y: 96, level: "normal" },
];

export function RoleShowcaseSection() {
  const [role, setRole] = useState<RoleKey>("patient");
  const [labIdx, setLabIdx] = useState(0);
  const [soapGenerated, setSoapGenerated] = useState(false);
  const [copilotIdx, setCopilotIdx] = useState(0);

  const lab = LAB_SAMPLES[labIdx];
  const copilot = COPILOT_PRESETS[copilotIdx];
  const roleIndex = role === "patient" ? 0 : role === "doctor" ? 1 : 2;
  const maxBar = Math.max(...copilot.bars.map((b) => b.val), 1);

  return (
    <section id="platform" className="py-16 lg:py-24">
      <div className="mb-8 flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-cyan-300">
            Unified AI Workspace
          </p>
          <h2 className="mt-2 text-3xl font-bold tracking-tight text-white sm:text-4xl">
            Built for every role in the loop
          </h2>
          <p className="mt-2 max-w-xl text-sm text-slate-400">
            Switch views below to preview the exact workflows shipped inside Med-Predict — zero sign-in required for this interactive demo.
          </p>
        </div>

        {/* GPU-composited sliding pill switcher */}
        <div
          role="tablist"
          aria-label="Preview workspace role"
          className="relative grid w-full max-w-sm grid-cols-3 rounded-2xl border border-white/10 bg-[#0b152d]/80 p-1 backdrop-blur-md"
        >
          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-y-1 left-1 w-[calc((100%-8px)/3)] rounded-xl bg-gradient-to-r from-blue-600 to-cyan-500 transition-transform duration-300 ease-out"
            style={{ transform: `translateX(${roleIndex * 100}%)` }}
          />
          {(
            [
              ["patient", "Patient", UserRound],
              ["doctor", "Doctor", Stethoscope],
              ["admin", "Admin", ShieldCheck],
            ] as const
          ).map(([key, label, Icon]) => {
            const active = role === key;
            return (
              <button
                key={key}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => setRole(key)}
                className={`relative z-10 flex items-center justify-center gap-1.5 rounded-xl px-3 py-2.5 text-xs font-semibold transition-colors ${
                  active ? "text-white" : "text-slate-400 hover:text-white"
                }`}
              >
                <Icon size={14} />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </div>

      <TiltCard maxTilt={3.5}>
        <div className="relative overflow-hidden rounded-3xl border border-white/10 bg-[#071126]/85 p-5 shadow-[0_24px_80px_rgba(2,8,24,0.65)] backdrop-blur-xl sm:p-8">
          {/* Top hairline highlight */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-cyan-400/60 to-transparent"
          />

          {/* PATIENT TAB */}
          {role === "patient" && (
            <div className="grid gap-6 lg:grid-cols-[1.05fr_1fr]">
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/25 bg-cyan-400/10 px-3 py-1 text-[11px] font-semibold text-cyan-200">
                    <ScanLine size={12} /> Gemini 2.5 Flash Vision
                  </span>
                  <span className="rounded-full border border-white/10 bg-white/5 px-2.5 py-1 text-[10px] font-medium text-slate-300">
                    In-memory · Zero storage
                  </span>
                </div>
                <h3 className="text-2xl font-bold text-white">
                  Lab Report &amp; Prescription Scanner
                </h3>
                <p className="text-sm leading-relaxed text-slate-300">
                  Upload any blood test PDF or prescription photo to highlight out-of-range markers, explain values in plain English, and prepare questions before seeing your doctor.
                </p>
                <div className="flex flex-wrap gap-2 pt-1">
                  {LAB_SAMPLES.map((s, idx) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setLabIdx(idx)}
                      className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                        labIdx === idx
                          ? "border-cyan-400/60 bg-cyan-400/15 text-cyan-100"
                          : "border-white/10 bg-white/5 text-slate-300 hover:border-white/25 hover:text-white"
                      }`}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
                <Link
                  href="/register"
                  className="inline-flex items-center gap-1.5 pt-1 text-xs font-semibold text-cyan-300 hover:text-cyan-200"
                >
                  Try with your own account <ArrowRight size={13} />
                </Link>
              </div>

              <div className="space-y-3 rounded-2xl border border-white/10 bg-[#040a18]/80 p-5">
                <p className="text-xs leading-relaxed text-slate-300">
                  {lab.summary}
                </p>
                <div className="space-y-3 pt-1">
                  {lab.markers.map((m) => (
                    <div key={m.name} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-white">
                          {m.name}{" "}
                          <span className="font-mono font-normal text-cyan-300">
                            {m.value}
                          </span>
                        </span>
                        <span className="font-mono text-[10px] text-slate-400">
                          {m.status} ({m.range})
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ease-out ${m.color}`}
                          style={{ width: `${m.pct}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
                <div className="border-t border-white/10 pt-3">
                  <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                    Questions to ask your doctor
                  </p>
                  <ul className="mt-1.5 space-y-1 text-[11px] text-slate-300">
                    {lab.questions.map((q) => (
                      <li key={q} className="flex items-start gap-1.5">
                        <CheckCircle2
                          size={12}
                          className="mt-0.5 shrink-0 text-teal-400"
                        />
                        <span>{q}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          )}

          {/* DOCTOR TAB */}
          {role === "doctor" && (
            <div className="grid gap-6 lg:grid-cols-[1.05fr_1fr]">
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-400/25 bg-teal-400/10 px-3 py-1 text-[11px] font-semibold text-teal-200">
                    <Sparkles size={12} /> Human-in-the-loop Copilot
                  </span>
                  <span className="rounded-full border border-white/10 bg-white/5 px-2.5 py-1 text-[10px] font-medium text-slate-300">
                    PII Redacted Before AI
                  </span>
                </div>
                <h3 className="text-2xl font-bold text-white">
                  10-Second Pre-Visit Brief &amp; SOAP Draft
                </h3>
                <p className="text-sm leading-relaxed text-slate-300">
                  Doctors open any accepted video visit and instantly scan allergies, recent symptom checks, and red flags — then structure rough notes into an editable SOAP draft before saving or issuing a signed Rx PDF.
                </p>
                <div className="flex flex-wrap gap-3 pt-1">
                  <button
                    type="button"
                    onClick={() => setSoapGenerated((v) => !v)}
                    className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-600 to-cyan-500 px-4 py-2.5 text-xs font-semibold text-white transition hover:brightness-110"
                  >
                    <ClipboardCheck size={14} />
                    {soapGenerated ? "Show Pre-Visit Brief" : "Draft SOAP Note"}
                  </button>
                  <Link
                    href="/doctor/login"
                    className="inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/5 px-4 py-2.5 text-xs font-semibold text-white hover:bg-white/10"
                  >
                    Doctor Portal <ArrowRight size={13} />
                  </Link>
                </div>
              </div>

              <div className="rounded-2xl border border-white/10 bg-[#040a18]/80 p-5 font-mono text-[11.5px] leading-relaxed">
                {!soapGenerated ? (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between border-b border-white/10 pb-2">
                      <span className="font-sans text-xs font-bold text-cyan-300">
                        Pre-Visit Brief · Anonymized Intake
                      </span>
                      <span className="rounded bg-amber-400/15 px-2 py-0.5 font-sans text-[10px] font-semibold text-amber-300">
                        Moderate
                      </span>
                    </div>
                    <p className="text-slate-200">
                      <span className="text-slate-400">Complaint:</span> 3 days
                      recurrent throbbing headache with light sensitivity.
                    </p>
                    <p className="text-rose-300">
                      <span className="text-rose-400/80">Allergies:</span>{" "}
                      Penicillin (documented in profile)
                    </p>
                    <p className="text-slate-300">
                      <span className="text-slate-400">Ask first:</span> Visual
                      aura? Recent sleep loss? Neck stiffness or fever?
                    </p>
                    <p className="text-teal-300">
                      <span className="text-slate-400">Hints:</span> Migraine
                      without aura · Tension headache · Dehydration
                    </p>
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between border-b border-white/10 pb-2">
                      <span className="font-sans text-xs font-bold text-teal-300">
                        Draft SOAP Note (Doctor Review Required)
                      </span>
                      <span className="rounded bg-teal-400/15 px-2 py-0.5 font-sans text-[10px] font-semibold text-teal-200">
                        G43.0?
                      </span>
                    </div>
                    <p className="text-slate-200">
                      <strong className="text-cyan-300">S:</strong> Unilateral
                      throbbing headache x3d, photophobia, mild nausea.
                    </p>
                    <p className="text-slate-300">
                      <strong className="text-cyan-300">O:</strong> Video visit.
                      Vitals not documented. Alert, comfortable at rest.
                    </p>
                    <p className="text-slate-200">
                      <strong className="text-cyan-300">A:</strong> Likely
                      migraine episode; screen for secondary causes.
                    </p>
                    <p className="text-emerald-200">
                      <strong className="text-cyan-300">P:</strong> Hydration,
                      dark-room rest, sleep log, 14-day review if worsening.
                    </p>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ADMIN TAB */}
          {role === "admin" && (
            <div className="grid gap-6 lg:grid-cols-[1.05fr_1fr]">
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-400/30 bg-blue-500/15 px-3 py-1 text-[11px] font-semibold text-blue-200">
                    <Activity size={12} /> Zero-PII Operations Radar
                  </span>
                  <span className="rounded-full border border-white/10 bg-white/5 px-2.5 py-1 text-[10px] font-medium text-slate-300">
                    Patient 360° + Reassignment
                  </span>
                </div>
                <h3 className="text-2xl font-bold text-white">
                  Ask Your Data &amp; Chennai Outbreak Map
                </h3>
                <p className="text-sm leading-relaxed text-slate-300">
                  Query anonymized platform aggregates in plain English, monitor 14-day Chennai symptom clusters, manage doctor credentials, and atomically reassign visits with audit trails.
                </p>
                <div className="flex flex-wrap gap-2">
                  {COPILOT_PRESETS.map((p, idx) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setCopilotIdx(idx)}
                      className={`rounded-xl border px-3 py-2 text-left text-[11.5px] font-semibold transition ${
                        copilotIdx === idx
                          ? "border-cyan-400/60 bg-cyan-400/15 text-cyan-100"
                          : "border-white/10 bg-white/5 text-slate-300 hover:border-white/25 hover:text-white"
                      }`}
                    >
                      {p.prompt}
                    </button>
                  ))}
                </div>
                <p className="rounded-xl border border-white/10 bg-[#040a18]/75 p-3 text-xs text-slate-300">
                  {copilot.answer}
                </p>
              </div>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-1">
                {/* Bar Breakdown */}
                <div className="rounded-2xl border border-white/10 bg-[#040a18]/80 p-4 space-y-2.5">
                  <p className="font-mono text-[10px] uppercase tracking-wider text-cyan-300">
                    Aggregated Snapshot (Demo)
                  </p>
                  {copilot.bars.map((b) => (
                    <div key={b.label} className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-slate-300">{b.label}</span>
                        <span className="font-mono font-bold text-white">
                          {b.val}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-blue-500 to-cyan-400 transition-all duration-500"
                          style={{
                            width: `${Math.max(8, (b.val / maxBar) * 100)}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                {/* Stylized Chennai Cluster Radar SVG */}
                <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-[#040a18]/80 p-3">
                  <div className="mb-1 flex items-center justify-between px-1">
                    <span className="inline-flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-slate-300">
                      <MapPin size={11} className="text-cyan-400" /> Chennai
                      Cluster Radar
                    </span>
                    <span className="text-[9.5px] text-slate-500">
                      Demo overlay
                    </span>
                  </div>
                  <svg
                    viewBox="0 0 220 156"
                    className="h-[136px] w-full"
                    aria-label="Stylized Chennai symptom cluster radar"
                  >
                    <defs>
                      <radialGradient id="radarGlow" cx="50%" cy="50%" r="50%">
                        <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.16" />
                        <stop offset="100%" stopColor="#22d3ee" stopOpacity="0" />
                      </radialGradient>
                    </defs>
                    <circle cx="110" cy="84" r="68" fill="url(#radarGlow)" stroke="rgba(148,163,184,0.14)" />
                    <circle cx="110" cy="84" r="44" fill="none" stroke="rgba(148,163,184,0.14)" strokeDasharray="3 4" />
                    <circle cx="110" cy="84" r="20" fill="none" stroke="rgba(34,211,238,0.22)" />
                    {RADAR_NODES.map((n) => {
                      const col =
                        n.level === "surge"
                          ? "#fb7185"
                          : n.level === "watch"
                            ? "#fbbf24"
                            : "#2dd4bf";
                      return (
                        <g key={n.area}>
                          <circle
                            cx={n.x}
                            cy={n.y}
                            r={n.level === "surge" ? 13 : 9}
                            fill={col}
                            fillOpacity="0.18"
                          />
                          <circle cx={n.x} cy={n.y} r="4" fill={col} />
                          <text
                            x={n.x + 8}
                            y={n.y + 3}
                            fill="#cbd5e1"
                            fontSize="8.5"
                            fontFamily="ui-monospace, monospace"
                          >
                            {n.area}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
              </div>
            </div>
          )}
        </div>
      </TiltCard>
    </section>
  );
}
