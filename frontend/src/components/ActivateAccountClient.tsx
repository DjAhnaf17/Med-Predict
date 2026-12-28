"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { AlertCircle, CheckCircle2, Loader2, Mail } from "lucide-react";

export function ActivateAccountClient() {
  const [doctor, setDoctor] = useState(false);
  const searchParams = useSearchParams();
  const id = searchParams.get("id") ?? "";
  const token = searchParams.get("token") ?? "";
  const hasParams = Boolean(id && token);

  const [state, setState] = useState<
    "ready" | "activating" | "success" | "error"
  >(hasParams ? "ready" : "error");
  const [message, setMessage] = useState<string>(
    hasParams
      ? ""
      : "This activation link is incomplete or invalid. Request a new link below."
  );
  const [maskedEmail, setMaskedEmail] = useState("");

  // Resend form state
  const [resendEmail, setResendEmail] = useState("");
  const [resending, setResending] = useState(false);
  const [resendNotice, setResendNotice] = useState<string | null>(null);
  const [resendError, setResendError] = useState<string | null>(null);

  async function handleActivate() {
    if (!hasParams) return;
    setState("activating");
    setMessage("");
    try {
      const res = await fetch("/api/auth/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, token }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setState("error");
        setMessage(
          data.error ?? "This activation link is invalid or has expired."
        );
        return;
      }
      setMaskedEmail(data.maskedEmail ?? "");
      setDoctor(data.doctor === true);
      setState("success");
      setMessage(
        data.alreadyActive
          ? "Your account was already activated. You can sign in below."
          : "Your account is active. You can sign in now."
      );
    } catch {
      setState("error");
      setMessage("Could not reach the server. Please try again.");
    }
  }

  async function handleResend(e: FormEvent) {
    e.preventDefault();
    setResendError(null);
    setResendNotice(null);
    if (!resendEmail.trim()) {
      setResendError("Enter your email address.");
      return;
    }
    setResending(true);
    try {
      const res = await fetch("/api/auth/activation/resend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: resendEmail.trim() }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setResendError(data.error ?? "Could not send activation email.");
        return;
      }
      setResendNotice(
        data.message ??
          "If an unverified account exists for that email, we’ve sent a new activation link."
      );
    } catch {
      setResendError("Could not reach the server. Please try again.");
    } finally {
      setResending(false);
    }
  }

  if (state === "success") {
    return (
      <div className="space-y-5">
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          <div>
            <p className="font-medium">{message}</p>
            {maskedEmail && (
              <p className="mt-0.5 text-xs text-emerald-800">{maskedEmail}</p>
            )}
          </div>
        </div>
        <Link
          href={doctor ? "/doctor/login?activated=1" : "/login?activated=1"}
          className="flex h-11 w-full items-center justify-center rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4]"
        >
          Continue to sign in
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {state === "ready" || state === "activating" ? (
        <>
          <p className="text-sm leading-relaxed text-slate-600">
            Click below to confirm your email address and activate your
            Med-Predict account.
          </p>
          <button
            type="button"
            disabled={state === "activating"}
            onClick={handleActivate}
            className="flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4] disabled:opacity-60"
          >
            {state === "activating" ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Activating…</span>
              </>
            ) : (
              <span>Activate my account</span>
            )}
          </button>
        </>
      ) : (
        <>
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            <span>{message}</span>
          </div>

          <form onSubmit={handleResend} className="space-y-3 border-t border-slate-100 pt-4">
            <label className="block text-xs font-medium text-slate-700">
              Need a new activation link?
              <div className="relative mt-1.5">
                <Mail className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <input
                  type="email"
                  required
                  value={resendEmail}
                  onChange={(e) => setResendEmail(e.target.value)}
                  placeholder="you@example.com"
                  className="h-10 w-full rounded-lg border border-slate-300 bg-white pr-3 pl-9 text-sm text-slate-900 placeholder-slate-400 focus:border-[#1246c8] focus:outline-none focus:ring-2 focus:ring-[#1246c8]/15"
                />
              </div>
            </label>
            {resendError && (
              <p className="text-xs text-red-700">{resendError}</p>
            )}
            {resendNotice && (
              <p className="text-xs text-emerald-700">{resendNotice}</p>
            )}
            <button
              type="submit"
              disabled={resending}
              className="flex h-10 w-full items-center justify-center rounded-lg border border-slate-300 bg-white text-sm font-medium text-slate-800 transition hover:bg-slate-50 disabled:opacity-60"
            >
              {resending ? "Sending…" : "Send new activation link"}
            </button>
          </form>
        </>
      )}

      <p className="text-center text-xs text-slate-500">
        Already activated?{" "}
        <Link href="/login" className="font-medium text-[#1246c8] hover:underline">
          Sign in
        </Link>
      </p>
    </div>
  );
}
