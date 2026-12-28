"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, ArrowRight, RotateCcw, ShieldCheck } from "lucide-react";

const ORIGINAL_DOSE = "500 mg · Twice daily · 5 days";
const TAMPERED_DOSE = "1000 mg · Three times daily · 10 days";

async function sha256Hex(input: string): Promise<string> {
  if (typeof window === "undefined" || !window.crypto?.subtle) {
    return "0000000000000000000000000000000000000000000000000000000000000000";
  }
  const digest = await window.crypto.subtle.digest(
    "SHA-256",
    new TextEncoder().encode(input)
  );
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function canonicalPayload(regimen: string) {
  return JSON.stringify({
    serial: "MPX-2026-DEMO9A4F",
    doctor: "Dr. Karthik Subramanian (Demo)",
    authority: "TNMC-DEMO",
    medication: "Paracetamol",
    regimen,
  });
}

export function RxTamperDemoCard() {
  const [regimen, setRegimen] = useState(ORIGINAL_DOSE);
  const [originalHash, setOriginalHash] = useState("");
  const [liveHash, setLiveHash] = useState("");

  useEffect(() => {
    let active = true;
    void sha256Hex(canonicalPayload(ORIGINAL_DOSE)).then((h) => {
      if (active) setOriginalHash(h);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    void sha256Hex(canonicalPayload(regimen)).then((h) => {
      if (active) setLiveHash(h);
    });
    return () => {
      active = false;
    };
  }, [regimen]);

  const modified = Boolean(originalHash && liveHash && originalHash !== liveHash);

  return (
    <section id="verify-rx" className="border-t border-slate-200 py-16 lg:py-20">
      <div className="grid items-center gap-10 lg:grid-cols-[0.95fr_1.05fr]">
        <div className="space-y-4">
          <h2 className="text-2xl font-semibold tracking-tight text-[#0f2544] sm:text-3xl">
            Verifiable prescriptions with SHA-256 checks
          </h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Prescriptions issued in Med-Predict include a serial number,
            SHA-256 content hash, HMAC server signature, and a QR code on the
            PDF. Try editing the dosage line to see how even a single character
            change breaks verification.
          </p>
          <div className="flex flex-wrap gap-2.5 pt-1">
            <button
              type="button"
              onClick={() =>
                setRegimen((prev) =>
                  prev === ORIGINAL_DOSE ? TAMPERED_DOSE : ORIGINAL_DOSE
                )
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 transition hover:bg-slate-50"
            >
              {modified ? (
                <>
                  <RotateCcw size={13} /> Restore original
                </>
              ) : (
                <>
                  <AlertTriangle size={13} /> Test an edit
                </>
              )}
            </button>
            <Link
              href="/verify-prescription"
              className="inline-flex items-center gap-1 rounded-lg bg-[#1246c8] px-3.5 py-2 text-xs font-medium text-white transition hover:bg-[#0e38a4]"
            >
              Open verification page <ArrowRight size={13} />
            </Link>
          </div>
          <p className="text-[11px] text-slate-500">
            Calculated locally using your browser&rsquo;s Web Crypto API. Demo
            specimen only, not valid for dispensing.
          </p>
        </div>

        <div
          className={`rounded-2xl border bg-white p-6 shadow-xs transition-colors ${
            modified ? "border-red-300" : "border-slate-200"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-4">
            <div>
              <p className="text-[11px] text-slate-500">Sample prescription</p>
              <p className="font-mono text-sm font-semibold text-[#0f2544]">
                MPX-2026-DEMO9A4F
              </p>
            </div>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium ${
                modified
                  ? "bg-red-50 text-red-700"
                  : "bg-emerald-50 text-emerald-700"
              }`}
            >
              {modified ? (
                <>
                  <AlertTriangle size={13} /> Modified
                </>
              ) : (
                <>
                  <ShieldCheck size={13} /> Verified
                </>
              )}
            </span>
          </div>

          <div className="mt-4 space-y-4 text-xs">
            <div className="grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-3.5">
              <div>
                <p className="text-[11px] text-slate-500">Doctor (demo)</p>
                <p className="mt-0.5 font-medium text-slate-900">
                  Dr. Karthik Subramanian
                </p>
              </div>
              <div>
                <p className="text-[11px] text-slate-500">Medication</p>
                <p className="mt-0.5 font-medium text-slate-900">Paracetamol</p>
              </div>
            </div>

            <label className="block">
              <span className="text-[11px] font-medium text-slate-600">
                Dosage line (edit to test hash mismatch)
              </span>
              <input
                type="text"
                value={regimen}
                onChange={(e) => setRegimen(e.target.value)}
                className={`mt-1.5 w-full rounded-lg border px-3 py-2 font-mono text-xs text-slate-900 focus:outline-none focus:ring-2 ${
                  modified
                    ? "border-red-300 focus:border-red-500 focus:ring-red-100"
                    : "border-slate-300 focus:border-[#1246c8] focus:ring-[#1246c8]/15"
                }`}
              />
            </label>

            <div className="space-y-1.5 rounded-xl bg-slate-50 p-3.5 font-mono text-[10.5px]">
              <p className="text-slate-500">Original SHA-256</p>
              <p className="break-all text-slate-800">
                {originalHash || "Computing…"}
              </p>
              <p className="pt-1 text-slate-500">Current SHA-256</p>
              <p
                className={`break-all font-semibold ${
                  modified ? "text-red-700" : "text-emerald-700"
                }`}
              >
                {liveHash || "Computing…"}
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
