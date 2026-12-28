"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import Link from "next/link";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  Mail,
} from "lucide-react";
import { evaluatePasswordStrength } from "@/lib/validation";

interface FieldErrors {
  fullName?: string;
  email?: string;
  password?: string;
  confirmPassword?: string;
  acceptedConsent?: string;
}

interface ActivationSentState {
  email: string;
  maskedEmail: string;
  deliveredVia: "smtp" | "dev_console";
  devPreviewUrl?: string;
}

export function RegisterForm() {
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [acceptedConsent, setAcceptedConsent] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const [sent, setSent] = useState<ActivationSentState | null>(null);
  const [resendCooldown, setResendCooldown] = useState(0);
  const [resendNotice, setResendNotice] = useState<string | null>(null);
  const [isResending, setIsResending] = useState(false);

  useEffect(() => {
    if (resendCooldown <= 0) return;
    const timer = setInterval(
      () => setResendCooldown((prev) => Math.max(0, prev - 1)),
      1000
    );
    return () => clearInterval(timer);
  }, [resendCooldown]);

  const strength = useMemo(() => evaluatePasswordStrength(password), [password]);
  const passwordsMatch =
    confirmPassword.length > 0 && password === confirmPassword;

  function clearFieldError(field: keyof FieldErrors) {
    setFieldErrors((prev) =>
      prev[field] ? { ...prev, [field]: undefined } : prev
    );
  }

  function validateClient(): boolean {
    const errors: FieldErrors = {};
    if (fullName.trim().length < 2) {
      errors.fullName = "Enter your full name (at least 2 characters).";
    }
    if (!email.trim()) {
      errors.email = "Email is required.";
    } else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      errors.email = "Enter a valid email address.";
    }
    if (password.length < 8) {
      errors.password = "Password must be at least 8 characters.";
    } else if (!strength.checks.uppercase) {
      errors.password = "Include at least one uppercase letter.";
    } else if (!strength.checks.number) {
      errors.password = "Include at least one number.";
    } else if (!strength.checks.symbol) {
      errors.password = "Include at least one symbol.";
    }
    if (!confirmPassword) {
      errors.confirmPassword = "Confirm your password.";
    } else if (password !== confirmPassword) {
      errors.confirmPassword = "Passwords do not match.";
    }
    if (!acceptedConsent) {
      errors.acceptedConsent = "Please confirm the notice below to continue.";
    }

    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFormError(null);
    if (!validateClient()) return;

    setIsSubmitting(true);
    try {
      const normalizedEmail = email.trim();
      const response = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fullName: fullName.trim(),
          email: normalizedEmail,
          password,
          confirmPassword,
          acceptedConsent,
        }),
      });

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        if (data.fieldErrors && typeof data.fieldErrors === "object") {
          setFieldErrors(data.fieldErrors);
        }
        setFormError(
          data.error ?? "Unable to create your account. Check your details."
        );
        return;
      }

      setPassword("");
      setConfirmPassword("");
      setSent({
        email: normalizedEmail,
        maskedEmail: data.maskedEmail ?? normalizedEmail,
        deliveredVia: data.deliveredVia === "dev_console" ? "dev_console" : "smtp",
        devPreviewUrl: data.devPreviewUrl,
      });
      setResendCooldown(30);
    } catch {
      setFormError("Unable to reach the server. Check your connection.");
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleResendActivation() {
    if (!sent || resendCooldown > 0 || isResending) return;
    setIsResending(true);
    setResendNotice(null);
    setFormError(null);
    try {
      const res = await fetch("/api/auth/activation/resend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: sent.email }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFormError(data.error ?? "Could not resend activation email.");
        return;
      }
      setResendNotice(
        data.message ?? "A new activation link has been sent to your inbox."
      );
      if (data.devPreviewUrl) {
        setSent((prev) =>
          prev ? { ...prev, devPreviewUrl: data.devPreviewUrl } : prev
        );
      }
      setResendCooldown(30);
    } catch {
      setFormError("Unable to resend right now. Please try again.");
    } finally {
      setIsResending(false);
    }
  }

  if (sent) {
    return (
      <div className="space-y-5">
        <div
          role="status"
          className="rounded-xl border border-slate-200 bg-slate-50 p-5 text-sm text-slate-700"
        >
          <div className="flex items-start gap-3">
            <Mail className="mt-0.5 h-5 w-5 shrink-0 text-[#1246c8]" />
            <div className="space-y-1.5">
              <p className="font-semibold text-[#0f2544]">
                Check your email to activate your account
              </p>
              <p className="leading-relaxed text-slate-600">
                We sent an activation link to{" "}
                <strong className="text-slate-900">{sent.maskedEmail}</strong>.
                Open that email and click <strong>Activate account</strong>{" "}
                before signing in.
              </p>
              <p className="text-xs text-slate-500">
                The link expires in 24 hours. Check Spam or Promotions if it
                doesn&rsquo;t arrive within a minute.
              </p>
            </div>
          </div>
        </div>

        {sent.devPreviewUrl && (
          <div className="rounded-lg border border-dashed border-amber-400 bg-amber-50 p-3 text-xs text-amber-900">
            <p className="font-medium">
              Local dev preview (SMTP not configured):
            </p>
            <a
              href={sent.devPreviewUrl}
              className="mt-1 block break-all font-mono text-[#1246c8] underline"
            >
              {sent.devPreviewUrl}
            </a>
          </div>
        )}

        {resendNotice && (
          <p className="flex items-center gap-1.5 text-xs font-medium text-emerald-700">
            <CheckCircle2 className="h-3.5 w-3.5" />
            <span>{resendNotice}</span>
          </p>
        )}

        {formError && (
          <p className="flex items-center gap-1.5 text-xs text-red-700">
            <AlertCircle className="h-3.5 w-3.5" />
            <span>{formError}</span>
          </p>
        )}

        <div className="space-y-2.5">
          <Link
            href="/login"
            className="flex h-11 w-full items-center justify-center rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4]"
          >
            Go to sign in
          </Link>
          <button
            type="button"
            disabled={resendCooldown > 0 || isResending}
            onClick={handleResendActivation}
            className="flex h-10 w-full items-center justify-center rounded-lg border border-slate-300 bg-white text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
          >
            {isResending
              ? "Sending…"
              : resendCooldown > 0
                ? `Resend activation email (${resendCooldown}s)`
                : "Resend activation email"}
          </button>
        </div>
      </div>
    );
  }

  const inputBase =
    "h-10 w-full rounded-lg border bg-white px-3 text-sm text-slate-900 placeholder-slate-400 transition focus:outline-none focus:ring-2";

  return (
    <form onSubmit={handleSubmit} noValidate className="space-y-4">
      {formError && (
        <div
          role="alert"
          aria-live="assertive"
          className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{formError}</span>
        </div>
      )}

      <div>
        <label
          htmlFor="register-name"
          className="mb-1 block text-xs font-medium text-slate-700"
        >
          Full name
        </label>
        <input
          id="register-name"
          name="fullName"
          type="text"
          autoComplete="name"
          placeholder="Your full name"
          value={fullName}
          onChange={(e) => {
            setFullName(e.target.value);
            clearFieldError("fullName");
          }}
          aria-invalid={Boolean(fieldErrors.fullName)}
          className={`${inputBase} ${
            fieldErrors.fullName
              ? "border-red-400 focus:border-red-500 focus:ring-red-100"
              : "border-slate-300 hover:border-slate-400 focus:border-[#1246c8] focus:ring-[#1246c8]/15"
          }`}
        />
        {fieldErrors.fullName && (
          <p className="mt-1 text-xs text-red-700">{fieldErrors.fullName}</p>
        )}
      </div>

      <div>
        <label
          htmlFor="register-email"
          className="mb-1 block text-xs font-medium text-slate-700"
        >
          Email address
        </label>
        <input
          id="register-email"
          name="email"
          type="email"
          autoComplete="email"
          inputMode="email"
          placeholder="you@example.com"
          value={email}
          onChange={(e) => {
            setEmail(e.target.value);
            clearFieldError("email");
          }}
          aria-invalid={Boolean(fieldErrors.email)}
          className={`${inputBase} ${
            fieldErrors.email
              ? "border-red-400 focus:border-red-500 focus:ring-red-100"
              : "border-slate-300 hover:border-slate-400 focus:border-[#1246c8] focus:ring-[#1246c8]/15"
          }`}
        />
        {fieldErrors.email && (
          <p className="mt-1 text-xs text-red-700">{fieldErrors.email}</p>
        )}
      </div>

      <div>
        <label
          htmlFor="register-password"
          className="mb-1 block text-xs font-medium text-slate-700"
        >
          Password
        </label>
        <div className="relative">
          <input
            id="register-password"
            name="password"
            type={showPassword ? "text" : "password"}
            autoComplete="new-password"
            placeholder="At least 8 characters"
            value={password}
            onChange={(e) => {
              setPassword(e.target.value);
              clearFieldError("password");
            }}
            aria-invalid={Boolean(fieldErrors.password)}
            className={`${inputBase} pr-10 ${
              fieldErrors.password
                ? "border-red-400 focus:border-red-500 focus:ring-red-100"
                : "border-slate-300 hover:border-slate-400 focus:border-[#1246c8] focus:ring-[#1246c8]/15"
            }`}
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
        {fieldErrors.password && (
          <p className="mt-1 text-xs text-red-700">{fieldErrors.password}</p>
        )}
      </div>

      <div>
        <label
          htmlFor="register-confirm"
          className="mb-1 block text-xs font-medium text-slate-700"
        >
          Confirm password
        </label>
        <div className="relative">
          <input
            id="register-confirm"
            name="confirmPassword"
            type={showConfirmPassword ? "text" : "password"}
            autoComplete="new-password"
            placeholder="Re-enter your password"
            value={confirmPassword}
            onChange={(e) => {
              setConfirmPassword(e.target.value);
              clearFieldError("confirmPassword");
            }}
            aria-invalid={Boolean(fieldErrors.confirmPassword)}
            className={`${inputBase} pr-10 ${
              fieldErrors.confirmPassword
                ? "border-red-400 focus:border-red-500 focus:ring-red-100"
                : passwordsMatch
                  ? "border-emerald-400 focus:border-emerald-500 focus:ring-emerald-100"
                  : "border-slate-300 hover:border-slate-400 focus:border-[#1246c8] focus:ring-[#1246c8]/15"
            }`}
          />
          <button
            type="button"
            onClick={() => setShowConfirmPassword((v) => !v)}
            aria-label={
              showConfirmPassword ? "Hide confirm password" : "Show confirm password"
            }
            className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-1 text-slate-400 hover:text-slate-700"
          >
            {showConfirmPassword ? <EyeOff size={16} /> : <Eye size={16} />}
          </button>
        </div>
        {fieldErrors.confirmPassword && (
          <p className="mt-1 text-xs text-red-700">
            {fieldErrors.confirmPassword}
          </p>
        )}
      </div>

      <div>
        <label className="flex cursor-pointer items-start gap-2.5 text-xs leading-relaxed text-slate-600">
          <input
            type="checkbox"
            checked={acceptedConsent}
            onChange={(e) => {
              setAcceptedConsent(e.target.checked);
              clearFieldError("acceptedConsent");
            }}
            className="mt-0.5 h-4 w-4 rounded border-slate-300 text-[#1246c8] focus:ring-[#1246c8]"
          />
          <span>
            I understand Med-Predict is an academic demo for informational use
            only and is not medical advice.
          </span>
        </label>
        {fieldErrors.acceptedConsent && (
          <p className="mt-1 text-xs text-red-700">
            {fieldErrors.acceptedConsent}
          </p>
        )}
      </div>

      <button
        type="submit"
        disabled={isSubmitting}
        className="flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#1246c8] text-sm font-medium text-white transition hover:bg-[#0e38a4] disabled:cursor-not-allowed disabled:opacity-60"
      >
        {isSubmitting ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Creating account…</span>
          </>
        ) : (
          <span>Create account</span>
        )}
      </button>

      <p className="pt-1 text-center text-xs text-slate-600">
        Already have an account?{" "}
        <Link href="/login" className="font-medium text-[#1246c8] hover:underline">
          Sign in
        </Link>
      </p>
    </form>
  );
}
