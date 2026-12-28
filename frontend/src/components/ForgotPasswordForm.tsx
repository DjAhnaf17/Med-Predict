"use client";

import { useState, type FormEvent } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import { AlertCircle, ArrowLeft, Loader2, Mail } from "lucide-react";

export function ForgotPasswordForm() {
  const login = useSearchParams().get("portal") === "doctor" ? "/doctor/login" : "/login";
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sentMessage, setSentMessage] = useState<string | null>(null);
  const [devPreviewUrl, setDevPreviewUrl] = useState<string | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    const trimmed = email.trim();
    if (!trimmed || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmed)) {
      setError("Enter a valid email address.");
      return;
    }

    setBusy(true);
    try {
      const res = await fetch("/api/auth/forgot-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: trimmed }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.error ?? "Could not send reset link.");
        return;
      }
      setSentMessage(
        data.message ??
          "If an account exists for that email, we’ve sent a password reset link."
      );
      if (data.devPreviewUrl) setDevPreviewUrl(data.devPreviewUrl);
    } catch {
      setError("Unable to reach the server. Check your connection.");
    } finally {
      setBusy(false);
    }
  }

  if (sentMessage) {
    return (
      <div className="space-y-5">
        <div
          role="status"
          className="rounded-xl border border-slate-200 bg-slate-50 p-5 text-sm text-slate-700"
        >
          <div className="flex items-start gap-3">
            <Mail className="mt-0.5 h-5 w-5 shrink-0 text-[#1246c8]" />
            <div className="space-y-1.5">
              <p className="font-semibold text-[#0f2544]">Check your email</p>
              <p className="leading-relaxed text-slate-600">{sentMessage}</p>
              <p className="text-xs text-slate-500">
                The link expires in 30 minutes and can only be used once. Check
                Spam if you don&rsquo;t see it right away.
              </p>
            </div>
          </div>
        </div>

        {devPreviewUrl && (
          <div className="rounded-lg border border-dashed border-amber-400 bg-amber-50 p-3 text-xs text-amber-900">
            <p className="font-medium">
              Local dev preview (SMTP not configured):
            </p>
            <a
              href={devPreviewUrl}
              className="mt-1 block break-all font-mono text-[#1246c8] underline"
            >
              {devPreviewUrl}
            </a>
          </div>
        )}

        <Link
          href={login}
          className="flex h-11 w-full items-center justify-center rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4]"
        >
          Back to sign in
        </Link>
      </div>
    );
  }

  return (
    <form onSubmit={handleSubmit} noValidate className="space-y-4">
      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{error}</span>
        </div>
      )}

      <div>
        <label
          htmlFor="forgot-email"
          className="mb-1 block text-xs font-medium text-slate-700"
        >
          Email address
        </label>
        <input
          id="forgot-email"
          type="email"
          autoComplete="email"
          inputMode="email"
          placeholder="you@example.com"
          value={email}
          onChange={(e) => {
            setEmail(e.target.value);
            if (error) setError(null);
          }}
          className="h-10 w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 placeholder-slate-400 transition hover:border-slate-400 focus:border-[#1246c8] focus:outline-none focus:ring-2 focus:ring-[#1246c8]/15"
        />
      </div>

      <button
        type="submit"
        disabled={busy}
        className="flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4] disabled:opacity-60"
      >
        {busy ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Sending link…</span>
          </>
        ) : (
          <span>Send reset link</span>
        )}
      </button>

      <div className="pt-1 text-center">
        <Link
          href={login}
          className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-[#1246c8]"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          <span>Back to sign in</span>
        </Link>
      </div>
    </form>
  );
}
