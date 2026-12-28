"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowRight,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { TiltCard } from "../motion/TiltCard";

const ORIGINAL_DOSE = "500 mg · Twice daily · 5 days";
const TAMPERED_DOSE = "1000 mg · Three times daily · 10 days";

async function sha256Hex(input: string): Promise<string> {
  if (typeof window === "undefined" || !window.crypto?.subtle) {
    return "0000000000000000000000000000000000000000000000000000000000000000";
  }
  const data = new TextEncoder().encode(input);
  const digest = await window.crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function buildCanonical(doseLine: string) {
  return JSON.stringify({
    serial: "MPX-2026-DEMO9A4F",
    doctor: "Dr. Karthik Subramanian (Demo)",
    authority: "TNMC-DEMO",
    medication: "Paracetamol",
    regimen: doseLine,
  });
}

export function RxTamperDemoCard() {
  const [regimen, setRegimen] = useState(ORIGINAL_DOSE);
  const [originalHash, setOriginalHash] = useState("");
  const [liveHash, setLiveHash] = useState("");

  useEffect(() => {
    let active = true;
    void sha256Hex(buildCanonical(ORIGINAL_DOSE)).then((h) => {
      if (active) setOriginalHash(h);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    void sha256Hex(buildCanonical(regimen)).then((h) => {
      if (active) setLiveHash(h);
    });
    return () => {
      active = false;
    };
  }, [regimen]);

  const tampered = Boolean(originalHash && liveHash && originalHash !== liveHash);

  return (
    <section id="verify-rx" className="pb-16 lg:pb-24">
      <div className="grid items-center gap-8 lg:grid-cols-[0.95fr_1.05fr]">
        <div className="space-y-4">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-cyan-300">
            Cryptographic Authenticity
          </p>
          <h2 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
            Every signed prescription is tamper-evident
          </h2>
          <p className="text-sm leading-relaxed text-slate-300">
            Real prescriptions issued inside Med-Predict carry a canonical{" "}
            <strong className="text-white">SHA-256 content hash</strong>,{" "}
            <strong className="text-white">HMAC-SHA256 server signature</strong>,
            and an embedded QR code emailed straight as a PDF. Edit even a single character below to watch the live browser hash break the seal.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <button
              type="button"
              onClick={() =>
                setRegimen((prev) =>
                  prev === ORIGINAL_DOSE ? TAMPERED_DOSE : ORIGINAL_DOSE
                )
              }
              className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition ${
                tampered
                  ? "bg-emerald-500 text-slate-950 hover:bg-emerald-400"
                  : "bg-rose-500/90 text-white hover:bg-rose-500"
              }`}
            >
              {tampered ? (
                <>
                  <RotateCcw size={14} /> Restore Original Record
                </>
              ) : (
                <>
                  <AlertTriangle size={14} /> Simulate Tampering
                </>
              )}
            </button>
            <Link
              href="/verify-prescription"
              className="inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/5 px-4 py-2.5 text-xs font-semibold text-white hover:bg-white/10"
            >
              Open Live Verifier <ArrowRight size={13} />
            </Link>
          </div>
          <p className="text-[11px] text-slate-500">
            Computed locally in your browser with Web Crypto API (`SHA-256`). Demo specimen only — not valid for dispensing.
          </p>
        </div>

        <TiltCard maxTilt={4.5}>
          <div
            className={`relative overflow-hidden rounded-3xl border p-6 shadow-2xl backdrop-blur-xl transition-colors duration-300 ${
              tampered
                ? "border-rose-500/50 bg-[#180914]/90"
                : "border-emerald-400/35 bg-[#061522]/90"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
              <div>
                <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-slate-400">
                  Med-Predict Signed Specimen
                </p>
                <p className="mt-0.5 font-mono text-sm font-bold text-white">
                  MPX-2026-DEMO9A4F
                </p>
              </div>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-bold tracking-wide transition-colors ${
                  tampered
                    ? "border-rose-400/50 bg-rose-500/20 text-rose-200"
                    : "border-emerald-400/40 bg-emerald-500/20 text-emerald-200"
                }`}
              >
                {tampered ? (
                  <>
                    <ShieldAlert size={14} /> TAMPERED
                  </>
                ) : (
                  <>
                    <ShieldCheck size={14} /> VERIFIED
                  </>
                )}
              </span>
            </div>

            <div className="mt-4 space-y-3 text-xs">
              <div className="grid grid-cols-2 gap-3 rounded-2xl border border-white/10 bg-[#040a18]/70 p-3.5">
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-slate-500">
                    Issuing Doctor
                  </p>
                  <p className="mt-0.5 font-semibold text-white">
                    Dr. Karthik Subramanian
                  </p>
                  <p className="font-mono text-[10px] text-slate-400">
                    TNMC-DEMO · Demo Profile
                  </p>
                </div>
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-slate-500">
                    Medication
                  </p>
                  <p className="mt-0.5 font-semibold text-white">Paracetamol</p>
                  <p className="text-[10px] text-slate-400">
                    Signed PDF + QR Enabled
                  </p>
                </div>
              </div>

              <label className="block">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Editable Dosage Field (try changing a number)
                </span>
                <input
                  type="text"
                  value={regimen}
                  onChange={(e) => setRegimen(e.target.value)}
                  className={`mt-1.5 w-full rounded-xl border bg-[#040a18]/90 px-3.5 py-2.5 font-mono text-xs text-white focus:outline-none ${
                    tampered
                      ? "border-rose-400/60 focus:border-rose-300"
                      : "border-emerald-400/35 focus:border-cyan-300"
                  }`}
                />
              </label>

              <div className="space-y-1.5 rounded-2xl border border-white/10 bg-[#040a18]/80 p-3.5 font-mono text-[10px]">
                <p className="text-slate-400">
                  Original SHA-256 (locked on issue):
                </p>
                <p className="break-all text-emerald-300">
                  {originalHash || "Computing…"}
                </p>
                <p className="pt-1 text-slate-400">Live recomputed SHA-256:</p>
                <p
                  className={`break-all font-bold ${
                    tampered ? "text-rose-300" : "text-emerald-300"
                  }`}
                >
                  {liveHash || "Computing…"}
                </p>
              </div>
            </div>
          </div>
        </TiltCard>
      </div>
    </section>
  );
}
