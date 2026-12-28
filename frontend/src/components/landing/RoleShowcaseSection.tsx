"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2 } from "lucide-react";

type RoleKey = "patient" | "doctor" | "admin";

const LAB_SAMPLES = [
  {
    id: "cbc",
    label: "CBC blood panel",
    summary:
      "Hemoglobin is slightly below the printed range while white blood cells and platelets are normal. Common follow-ups include iron studies or a repeat test.",
    markers: [
      { name: "Hemoglobin", value: "10.8 g/dL", range: "12.0–15.5", status: "Low", pct: 34, color: "bg-amber-500" },
      { name: "WBC Count", value: "6.4 ×10³/µL", range: "4.0–11.0", status: "Normal", pct: 56, color: "bg-emerald-600" },
      { name: "Platelets", value: "248 ×10³/µL", range: "150–400", status: "Normal", pct: 62, color: "bg-emerald-600" },
    ],
    questions: [
      "Could low iron or vitamin B12 explain the hemoglobin reading?",
      "Should I repeat this CBC in 6–8 weeks?",
    ],
  },
  {
    id: "metabolic",
    label: "HbA1c & lipid panel",
    summary:
      "HbA1c is in the borderline range and LDL cholesterol is elevated. Doctors typically discuss diet adjustments and a routine repeat test.",
    markers: [
      { name: "HbA1c", value: "6.1%", range: "4.0–5.6", status: "High", pct: 76, color: "bg-orange-500" },
      { name: "LDL Cholesterol", value: "148 mg/dL", range: "< 100", status: "High", pct: 84, color: "bg-red-500" },
      { name: "HDL Cholesterol", value: "54 mg/dL", range: "> 40", status: "Normal", pct: 64, color: "bg-emerald-600" },
    ],
    questions: [
      "Which dietary changes help lower HbA1c first?",
      "Do I need a fasting lipid retest in 3 months?",
    ],
  },
];

const OPS_PRESETS = [
  {
    id: "conditions",
    prompt: "Top reported conditions (14 days)",
    answer:
      "Respiratory and viral fever checks make up the largest share of recent intake volume, with most visits triaged as mild or moderate.",
    bars: [
      { label: "Viral Fever", val: 38 },
      { label: "Migraine", val: 22 },
      { label: "Allergy", val: 19 },
      { label: "GERD", val: 11 },
    ],
  },
  {
    id: "ops",
    prompt: "Credential & prescription summary",
    answer:
      "Admins review doctor credentials before slot publishing, reassign visits with conflict checks, and audit every prescription issuance or revocation.",
    bars: [
      { label: "Verified doctors", val: 92 },
      { label: "Signed Rx PDFs", val: 100 },
      { label: "Email delivered", val: 96 },
      { label: "Audit logged", val: 100 },
    ],
  },
];

export function RoleShowcaseSection() {
  const [role, setRole] = useState<RoleKey>("patient");
  const [labIdx, setLabIdx] = useState(0);
  const [showSoap, setShowSoap] = useState(false);
  const [opsIdx, setOpsIdx] = useState(0);

  const lab = LAB_SAMPLES[labIdx];
  const ops = OPS_PRESETS[opsIdx];
  const maxBar = Math.max(...ops.bars.map((b) => b.val), 1);

  return (
    <section id="platform" className="border-t border-slate-200 py-16 lg:py-20">
      <div className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-[#0f2544] sm:text-3xl">
            One workflow for patients, doctors, and admins
          </h2>
          <p className="mt-2 max-w-xl text-sm text-slate-600">
            Preview sample screens from each portal below. Everything uses
            fictional demo data.
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Portal view"
          className="inline-flex w-fit rounded-lg border border-slate-200 bg-white p-1"
        >
          {(
            [
              ["patient", "Patient"],
              ["doctor", "Doctor"],
              ["admin", "Admin"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              role="tab"
              type="button"
              aria-selected={role === key}
              onClick={() => setRole(key)}
              className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition ${
                role === key
                  ? "bg-[#1246c8] text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-8 rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-8">
        {role === "patient" && (
          <div className="grid gap-8 lg:grid-cols-[1fr_1.05fr]">
            <div className="space-y-4">
              <p className="text-xs font-medium text-[#1246c8]">
                Lab report &amp; prescription reader
              </p>
              <h3 className="text-xl font-semibold text-[#0f2544]">
                Plain-language explanations for uploaded reports
              </h3>
              <p className="text-sm leading-relaxed text-slate-600">
                Upload a blood test PDF or prescription photo to flag values
                outside the printed range and prepare practical questions for
                your appointment. Uploaded files are not saved to disk.
              </p>
              <div className="flex flex-wrap gap-2">
                {LAB_SAMPLES.map((sample, idx) => (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => setLabIdx(idx)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      labIdx === idx
                        ? "border-[#1246c8] bg-[#eff4ff] text-[#1246c8]"
                        : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
              <Link
                href="/register"
                className="inline-flex items-center gap-1.5 pt-1 text-xs font-medium text-[#1246c8] hover:underline"
              >
                Create an account to try it <ArrowRight size={13} />
              </Link>
            </div>

            <div className="space-y-4 rounded-xl border border-slate-200 bg-slate-50 p-5">
              <p className="text-xs leading-relaxed text-slate-700">
                {lab.summary}
              </p>
              <div className="space-y-3">
                {lab.markers.map((m) => (
                  <div key={m.name} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-900">
                        {m.name}{" "}
                        <span className="font-mono text-slate-600">
                          {m.value}
                        </span>
                      </span>
                      <span className="text-[11px] text-slate-500">
                        {m.status} · Ref {m.range}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${m.color}`}
                        style={{ width: `${m.pct}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              <div className="border-t border-slate-200 pt-3">
                <p className="text-[11px] font-medium text-slate-500">
                  Suggested questions for your doctor
                </p>
                <ul className="mt-1.5 space-y-1 text-xs text-slate-700">
                  {lab.questions.map((q) => (
                    <li key={q} className="flex items-start gap-1.5">
                      <CheckCircle2
                        size={13}
                        className="mt-0.5 shrink-0 text-emerald-600"
                      />
                      <span>{q}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        {role === "doctor" && (
          <div className="grid gap-8 lg:grid-cols-[1fr_1.05fr]">
            <div className="space-y-4">
              <p className="text-xs font-medium text-[#1246c8]">
                Doctor consultation workspace
              </p>
              <h3 className="text-xl font-semibold text-[#0f2544]">
                Pre-visit summary and editable SOAP note drafts
              </h3>
              <p className="text-sm leading-relaxed text-slate-600">
                Review shared symptom checks, allergies, and visit history
                before joining the call. Draft structured notes in one click,
                edit freely, and email signed prescription PDFs after review.
              </p>
              <div className="flex flex-wrap gap-2.5">
                <button
                  type="button"
                  onClick={() => setShowSoap((v) => !v)}
                  className="rounded-lg bg-[#1246c8] px-3.5 py-2 text-xs font-medium text-white transition hover:bg-[#0e38a4]"
                >
                  {showSoap ? "View pre-visit brief" : "Preview SOAP note draft"}
                </button>
                <Link
                  href="/doctor/login"
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Doctor sign in <ArrowRight size={13} />
                </Link>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 text-xs leading-relaxed">
              {!showSoap ? (
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between border-b border-slate-200 pb-2">
                    <span className="font-semibold text-[#0f2544]">
                      Pre-visit brief (sample)
                    </span>
                    <span className="rounded bg-amber-100 px-2 py-0.5 text-[10.5px] font-medium text-amber-800">
                      Moderate
                    </span>
                  </div>
                  <p className="text-slate-700">
                    <strong>Reason:</strong> 3 days of throbbing headache with
                    light sensitivity.
                  </p>
                  <p className="text-red-700">
                    <strong>Allergies:</strong> Penicillin (from profile)
                  </p>
                  <p className="text-slate-700">
                    <strong>Questions to ask:</strong> Any visual aura? Recent
                    sleep changes? Neck stiffness or fever?
                  </p>
                  <p className="text-slate-600">
                    <strong>Considerations:</strong> Migraine without aura,
                    tension headache, dehydration.
                  </p>
                </div>
              ) : (
                <div className="space-y-2 font-mono text-[11.5px] text-slate-800">
                  <div className="flex items-center justify-between border-b border-slate-200 pb-2 font-sans">
                    <span className="text-xs font-semibold text-[#0f2544]">
                      SOAP note draft (editable by clinician)
                    </span>
                    <span className="text-[11px] text-slate-500">G43.0?</span>
                  </div>
                  <p>
                    <strong>S:</strong> Unilateral headache ×3d, photophobia,
                    mild nausea.
                  </p>
                  <p>
                    <strong>O:</strong> Video visit. Vitals not documented.
                    Alert at rest.
                  </p>
                  <p>
                    <strong>A:</strong> Likely migraine episode; rule out
                    secondary causes.
                  </p>
                  <p>
                    <strong>P:</strong> Hydration, dark-room rest, sleep log,
                    follow up if worsening.
                  </p>
                </div>
              )}
            </div>
          </div>
        )}

        {role === "admin" && (
          <div className="grid gap-8 lg:grid-cols-[1fr_1.05fr]">
            <div className="space-y-4">
              <p className="text-xs font-medium text-[#1246c8]">
                Admin panel
              </p>
              <h3 className="text-xl font-semibold text-[#0f2544]">
                Patient 360°, doctor onboarding, and aggregate insights
              </h3>
              <p className="text-sm leading-relaxed text-slate-600">
                Manage accounts, verify doctor credentials, reassign upcoming
                visits without overlaps, and inspect anonymized symptom trends
                by Chennai neighborhood.
              </p>
              <div className="flex flex-wrap gap-2">
                {OPS_PRESETS.map((preset, idx) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => setOpsIdx(idx)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      opsIdx === idx
                        ? "border-[#1246c8] bg-[#eff4ff] text-[#1246c8]"
                        : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {preset.prompt}
                  </button>
                ))}
              </div>
              <p className="text-xs leading-relaxed text-slate-600">
                {ops.answer}
              </p>
            </div>

            <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-5">
              <p className="text-xs font-semibold text-[#0f2544]">
                Sample breakdown (demo data)
              </p>
              <div className="space-y-3">
                {ops.bars.map((bar) => (
                  <div key={bar.label} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-700">{bar.label}</span>
                      <span className="font-mono font-semibold text-[#0f2544]">
                        {bar.val}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className="h-full rounded-full bg-[#1246c8] transition-all duration-300"
                        style={{
                          width: `${Math.max(8, (bar.val / maxBar) * 100)}%`,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
