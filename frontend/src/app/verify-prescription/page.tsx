"use client";

import { useState, useEffect, type FormEvent } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";

type VerifyResponse = {
  status: "VERIFIED" | "LEGACY_VERIFIED" | "REVOKED" | "EXPIRED" | "TAMPERED";
  reference: string;
  serial: string;
  approvedAt: string;
  issuedAt: string;
  expiresAt: string | null;
  reason: string;
  algorithm: string;
  contentHash: string;
  expectedHashMatch: boolean | null;
  signatureMatch: boolean | null;
  doctor: {
    name: string;
    specialty: string | null;
    authority: string;
    registration: string;
    credentialStatus: string;
  };
  patientMasked: string;
  medicationCount: number;
  revokedAt: string | null;
};

const STATUS_STYLE: Record<
  VerifyResponse["status"],
  { label: string; bg: string; border: string; text: string; Icon: typeof ShieldCheck }
> = {
  VERIFIED: {
    label: "Signature Verified",
    bg: "bg-emerald-50",
    border: "border-emerald-200",
    text: "text-emerald-800",
    Icon: ShieldCheck,
  },
  LEGACY_VERIFIED: {
    label: "Legacy Reference Matched",
    bg: "bg-blue-50",
    border: "border-blue-200",
    text: "text-blue-800",
    Icon: CheckCircle2,
  },
  EXPIRED: {
    label: "Prescription Expired",
    bg: "bg-amber-50",
    border: "border-amber-200",
    text: "text-amber-800",
    Icon: Clock,
  },
  REVOKED: {
    label: "Prescription Revoked",
    bg: "bg-rose-50",
    border: "border-rose-200",
    text: "text-rose-800",
    Icon: XCircle,
  },
  TAMPERED: {
    label: "Integrity Check Failed",
    bg: "bg-rose-50",
    border: "border-rose-200",
    text: "text-rose-800",
    Icon: ShieldAlert,
  },
};

export default function Verify() {
  const [result, setResult] = useState<VerifyResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [hashInput, setHashInput] = useState("");
  const [manualCode, setManualCode] = useState("");

  async function verifyCode(code: string, expectedHash?: string) {
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await fetch("/api/verify-prescription", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          code: code.trim(),
          ...(expectedHash?.trim() ? { expectedHash: expectedHash.trim() } : {}),
        }),
        cache: "no-store",
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Unrecognized reference.");
      } else {
        setResult(data as VerifyResponse);
      }
    } catch {
      setError("Unable to check reference. Reload to retry.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    const code = location.hash.slice(1);
    if (!code) {
      queueMicrotask(() => {
        if (!active) return;
        setLoading(false);
        setError(
          "Scan a Med-Predict prescription QR code or paste its 64-character reference code below.",
        );
      });
      return () => {
        active = false;
      };
    }

    fetch("/api/verify-prescription", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: code.trim() }),
      cache: "no-store",
    })
      .then(async (res) => {
        const data = await res.json();
        if (!active) return;
        setManualCode(code);
        if (!res.ok) {
          setError(data.error || "Unrecognized reference.");
        } else {
          setResult(data as VerifyResponse);
        }
      })
      .catch(() => {
        if (active) setError("Unable to check reference. Reload to retry.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void verifyCode(manualCode, hashInput);
  }

  const badge = result ? STATUS_STYLE[result.status] : null;
  const BadgeIcon = badge?.Icon ?? ShieldCheck;

  return (
    <main className="min-h-screen bg-[#f4f7fc] px-4 py-10 text-[#0f2544]">
      <div className="mx-auto max-w-2xl space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-[#1246c8]">
              Med-Predict Authenticity Portal
            </p>
            <h1 className="mt-1 text-2xl font-bold tracking-tight">
              Prescription Verification
            </h1>
          </div>
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#dce5f7] bg-white px-3 py-2 text-xs font-semibold text-[#1246c8] hover:bg-[#eff4ff]"
          >
            <ArrowLeft size={14} /> Home
          </Link>
        </div>

        {loading && (
          <div className="rounded-2xl border border-[#dce5f7] bg-white p-6 text-sm text-[#5a6b84] shadow-sm">
            Verifying cryptographic record…
          </div>
        )}

        {!loading && error && !result && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50 p-5 text-sm text-amber-900">
            <p className="flex items-center gap-2 font-semibold">
              <AlertTriangle size={16} /> {error}
            </p>
          </div>
        )}

        {result && badge && (
          <section className="overflow-hidden rounded-2xl border border-[#dce5f7] bg-white shadow-sm">
            <div className={`border-b ${badge.border} ${badge.bg} px-6 py-5`}>
              <div className={`flex items-center gap-2.5 text-lg font-bold ${badge.text}`}>
                <BadgeIcon size={22} />
                <span>{badge.label}</span>
              </div>
              <p className={`mt-1 text-sm ${badge.text} opacity-90`}>{result.reason}</p>
            </div>

            <div className="grid gap-4 p-6 sm:grid-cols-2">
              <div className="rounded-xl bg-[#f7f9fe] p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-[#5a6b84]">
                  Serial / Reference
                </p>
                <p className="mt-1 font-mono text-sm font-bold text-[#0f2544]">
                  {result.serial}
                </p>
                <p className="font-mono text-xs text-[#5a6b84]">Ref: {result.reference}</p>
              </div>
              <div className="rounded-xl bg-[#f7f9fe] p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-[#5a6b84]">
                  Patient (Masked for Privacy)
                </p>
                <p className="mt-1 text-sm font-bold text-[#0f2544]">
                  {result.patientMasked}
                </p>
                <p className="text-xs text-[#5a6b84]">
                  {result.medicationCount} medication item(s) recorded
                </p>
              </div>
              <div className="rounded-xl bg-[#f7f9fe] p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-[#5a6b84]">
                  Issuing Doctor
                </p>
                <p className="mt-1 text-sm font-bold text-[#0f2544]">
                  {result.doctor.name}
                </p>
                <p className="text-xs text-[#5a6b84]">
                  {result.doctor.authority} · {result.doctor.registration} ({result.doctor.credentialStatus})
                </p>
              </div>
              <div className="rounded-xl bg-[#f7f9fe] p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-[#5a6b84]">
                  Issued / Valid Until
                </p>
                <p className="mt-1 text-sm font-semibold text-[#0f2544]">
                  {new Date(result.issuedAt).toLocaleString()}
                </p>
                <p className="text-xs text-[#5a6b84]">
                  {result.expiresAt
                    ? `Expires ${new Date(result.expiresAt).toLocaleDateString()}`
                    : "Legacy record (no expiry stamp)"}
                </p>
              </div>
            </div>

            <div className="border-t border-[#e5ecf8] bg-[#fafcff] px-6 py-4 space-y-2">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-[#5a6b84]">
                Cryptographic Fingerprint ({result.algorithm})
              </p>
              <p className="break-all font-mono text-xs text-[#0f2544]">
                {result.contentHash}
              </p>
              {result.expectedHashMatch !== null && (
                <p
                  className={`text-xs font-semibold ${
                    result.expectedHashMatch ? "text-emerald-700" : "text-rose-700"
                  }`}
                >
                  {result.expectedHashMatch
                    ? "✓ Entered SHA-256 hash matches the signed database record exactly."
                    : "✕ Entered SHA-256 hash does NOT match — the copy may have been altered."}
                </p>
              )}
            </div>
          </section>
        )}

        <form
          onSubmit={onSubmit}
          className="rounded-2xl border border-[#dce5f7] bg-white p-5 shadow-sm space-y-3"
        >
          <p className="text-sm font-semibold text-[#0f2544]">
            Manual Verification / Compare Document SHA-256 Hash
          </p>
          <label className="block text-xs font-medium text-[#5a6b84]">
            64-char Reference Code
            <input
              value={manualCode}
              onChange={(e) => setManualCode(e.target.value)}
              placeholder="Paste reference code from QR URL"
              className="mt-1 w-full rounded-xl border border-[#d6e0f2] px-3 py-2 font-mono text-xs text-[#0f2544] focus:border-[#1246c8] focus:outline-none"
            />
          </label>
          <label className="block text-xs font-medium text-[#5a6b84]">
            Optional SHA-256 Fingerprint (from PDF)
            <input
              value={hashInput}
              onChange={(e) => setHashInput(e.target.value)}
              placeholder="Optional 64-char hex hash to cross-check PDF fingerprint"
              className="mt-1 w-full rounded-xl border border-[#d6e0f2] px-3 py-2 font-mono text-xs text-[#0f2544] focus:border-[#1246c8] focus:outline-none"
            />
          </label>
          <button
            type="submit"
            disabled={loading || !manualCode.trim()}
            className="rounded-xl bg-[#1246c8] px-4 py-2 text-sm font-semibold text-white hover:bg-[#0f3aa6] disabled:opacity-50"
          >
            Verify Record
          </button>
        </form>

        <p className="text-center text-xs text-[#5a6b84]">
          Academic demo verification portal · Full medication details remain private inside the authenticated patient/doctor portal and are never exposed on public QR lookups.
        </p>
      </div>
    </main>
  );
}
