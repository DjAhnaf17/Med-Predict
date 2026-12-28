"use client";

import { useMemo, useState, type FormEvent } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
} from "lucide-react";
import { evaluatePasswordStrength } from "@/lib/validation";

export function ResetPasswordForm() {
  const [doctor, setDoctor] = useState(false);
  const searchParams = useSearchParams();
  const id = searchParams.get("id") ?? "";
  const token = searchParams.get("token") ?? "";
  const hasParams = Boolean(id && token);

  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(
    hasParams
      ? null
      : "This reset link is incomplete or invalid. Request a new link below."
  );
  const [done, setDone] = useState(false);

  const strength = useMemo(() => evaluatePasswordStrength(password), [password]);
  const passwordsMatch =
    confirmPassword.length > 0 && password === confirmPassword;

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!hasParams) return;
    setError(null);

    if (password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    if (!strength.checks.uppercase) {
      setError("Include at least one uppercase letter.");
      return;
    }
    if (!strength.checks.number) {
      setError("Include at least one number.");
      return;
    }
    if (!strength.checks.symbol) {
      setError("Include at least one symbol.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setBusy(true);
    try {
      const res = await fetch("/api/auth/reset-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, token, password, confirmPassword }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.error ?? "This reset link is invalid or has expired.");
        return;
      }
      setPassword("");
      setConfirmPassword("");
      setDoctor(data.doctor === true);
      setDone(true);
    } catch {
      setError("Unable to reach the server. Check your connection.");
    } finally {
      setBusy(false);
    }
  }

  if (done) {
    return (
      <div className="space-y-5">
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          <span>
            Your password has been updated and all previous sessions were signed
            out. You can sign in now.
          </span>
        </div>
        <Link
          href={doctor ? "/doctor/login?reset=1" : "/login?reset=1"}
          className="flex h-11 w-full items-center justify-center rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4]"
        >
          Continue to sign in
        </Link>
      </div>
    );
  }

  if (!hasParams) {
    return (
      <div className="space-y-4">
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{error}</span>
        </div>
        <Link
          href="/forgot-password"
          className="flex h-10 w-full items-center justify-center rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4]"
        >
          Request a new reset link
        </Link>
      </div>
    );
  }

  const inputBase =
    "h-10 w-full rounded-lg border bg-white px-3 pr-10 text-sm text-slate-900 placeholder-slate-400 transition focus:outline-none focus:ring-2";

  return (
    <form onSubmit={handleSubmit} noValidate className="space-y-4">
      {error && (
        <div
          role="alert"
          className="space-y-1.5 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-800"
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            <span>{error}</span>
          </div>
          <Link
            href="/forgot-password"
            className="ml-6 inline-block text-xs font-medium text-[#1246c8] underline"
          >
            Request a new reset link
          </Link>
        </div>
      )}

      <div>
        <label
          htmlFor="reset-password"
          className="mb-1 block text-xs font-medium text-slate-700"
        >
          New password
        </label>
        <div className="relative">
          <input
            id="reset-password"
            type={showPassword ? "text" : "password"}
            autoComplete="new-password"
            placeholder="At least 8 characters"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className={`${inputBase} border-slate-300 hover:border-slate-400 focus:border-[#1246c8] focus:ring-[#1246c8]/15`}
          />
          <button
            type="button"
            onClick={() => setShowPassword((v) => !v)}
            aria-label={showPassword ? "Hide password" : "Show password"}
            className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-1 text-slate-400 hover:text-slate-700"
          >
            {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
          </button>
        </div>
        {password.length > 0 && (
          <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-slate-500">
            {[
              [strength.checks.length, "8+ characters"],
              [strength.checks.uppercase, "Uppercase letter"],
              [strength.checks.number, "Number"],
              [strength.checks.symbol, "Symbol"],
            ].map(([ok, label]) => (
              <span
                key={String(label)}
                className={`inline-flex items-center gap-1 ${
                  ok ? "text-emerald-700" : "text-slate-500"
                }`}
              >
                <Check size={12} className={ok ? "opacity-100" : "opacity-30"} />
                {label}
              </span>
            ))}
          </div>
        )}
      </div>

      <div>
        <label
          htmlFor="reset-confirm"
          className="mb-1 block text-xs font-medium text-slate-700"
        >
          Confirm new password
        </label>
        <div className="relative">
          <input
            id="reset-confirm"
            type={showConfirm ? "text" : "password"}
            autoComplete="new-password"
            placeholder="Re-enter your new password"
            value={confirmPassword}
            onChange={(e) => setConfirmPassword(e.target.value)}
            className={`${inputBase} ${
              passwordsMatch
                ? "border-emerald-400 focus:border-emerald-500 focus:ring-emerald-100"
                : "border-slate-300 hover:border-slate-400 focus:border-[#1246c8] focus:ring-[#1246c8]/15"
            }`}
          />
          <button
            type="button"
            onClick={() => setShowConfirm((v) => !v)}
            aria-label={
              showConfirm ? "Hide confirm password" : "Show confirm password"
            }
            className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-1 text-slate-400 hover:text-slate-700"
          >
            {showConfirm ? <EyeOff size={16} /> : <Eye size={16} />}
          </button>
        </div>
      </div>

      <button
        type="submit"
        disabled={busy}
        className="flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4] disabled:opacity-60"
      >
        {busy ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Updating password…</span>
          </>
        ) : (
          <span>Update password</span>
        )}
      </button>
    </form>
  );
}
