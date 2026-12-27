"use client";

import { useMemo, useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  AlertCircle,
  ArrowRight,
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
  User,
} from "lucide-react";
import { evaluatePasswordStrength } from "@/lib/validation";

interface FieldErrors {
  fullName?: string;
  email?: string;
  password?: string;
  confirmPassword?: string;
  acceptedConsent?: string;
}

export function RegisterForm() {
  const router = useRouter();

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

  const strength = useMemo(() => evaluatePasswordStrength(password), [password]);
  const passwordsMatch =
    confirmPassword.length > 0 && password === confirmPassword;

  const strengthBarColor =
    strength.score <= 1
      ? "bg-[#e06b53]"
      : strength.score === 2
        ? "bg-[#f2b73b]"
        : strength.score === 3
          ? "bg-[#2bb3c0]"
          : "bg-[#1e9e5a]";

  const strengthTextColor =
    strength.score <= 1
      ? "text-[#c23f28]"
      : strength.score === 2
        ? "text-[#b87b0a]"
        : strength.score === 3
          ? "text-[#17838e]"
          : "text-[#167e46]";

  function clearFieldError(field: keyof FieldErrors) {
    setFieldErrors((prev) =>
      prev[field] ? { ...prev, [field]: undefined } : prev
    );
  }

  function validateClient(): boolean {
    const errors: FieldErrors = {};
    if (fullName.trim().length < 2) {
      errors.fullName = "Full name must be at least 2 characters.";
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
      errors.confirmPassword = "Please confirm your password.";
    } else if (password !== confirmPassword) {
      errors.confirmPassword = "Passwords do not match.";
    }
    if (!acceptedConsent) {
      errors.acceptedConsent =
        "Please acknowledge the notice above to continue.";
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
      const response = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fullName: fullName.trim(),
          email: email.trim(),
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
          data.error ?? "Unable to create your account. Please check your details."
        );
        return;
      }

      if (data.activationRequired && data.challengeId) {
        const params = new URLSearchParams({
          activate: "1",
          challengeId: data.challengeId,
          masked: data.maskedEmail ?? email.trim(),
          via: data.deliveredVia ?? "smtp",
        });
        if (data.devPreviewOtp) {
          params.set("devOtp", data.devPreviewOtp);
        }
        router.replace(`/login?${params.toString()}`);
        return;
      }

      router.replace("/login?registered=1");
      router.refresh();
    } catch {
      setFormError("Unable to reach the server. Please check your connection.");
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} noValidate className="space-y-3.5">
      {formError && (
        <div
          role="alert"
          aria-live="assertive"
          className="flex items-start gap-2.5 rounded-xl border border-[#f2b5a8] bg-[#fef1ee] px-3.5 py-3 text-sm text-[#a63421]"
        >
          <AlertCircle
            className="mt-0.5 h-4 w-4 shrink-0 text-[#d14d35]"
            aria-hidden="true"
          />
          <span>{formError}</span>
        </div>
      )}

      {/* Full Name */}
      <div className="space-y-1.5">
        <label
          htmlFor="register-name"
          className="block text-xs font-semibold text-[#0f2544]"
        >
          Full name
        </label>
        <div className="relative">
          <User
            className="pointer-events-none absolute top-1/2 left-3.5 h-[18px] w-[18px] -translate-y-1/2 text-[#7386a3]"
            aria-hidden="true"
          />
          <input
            id="register-name"
            name="fullName"
            type="text"
            autoComplete="name"
            placeholder="Your name"
            value={fullName}
            onChange={(e) => {
              setFullName(e.target.value);
              clearFieldError("fullName");
            }}
            aria-invalid={Boolean(fieldErrors.fullName)}
            className={`h-11 w-full rounded-xl border bg-[#f3f6fd] pr-4 pl-11 text-sm text-[#0f2544] placeholder-[#8b9bb4] transition focus:bg-white focus:outline-none focus:ring-4 ${
              fieldErrors.fullName
                ? "border-[#e06b53] focus:border-[#d14d35] focus:ring-[#e06b53]/15"
                : "border-[#dce5f7] hover:border-[#bfd0f2] focus:border-[#1246c8] focus:ring-[#1246c8]/12"
            }`}
          />
        </div>
        {fieldErrors.fullName && (
          <p
            role="alert"
            className="flex items-center gap-1.5 text-xs text-[#c23f28]"
          >
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fieldErrors.fullName}</span>
          </p>
        )}
      </div>

      {/* Email */}
      <div className="space-y-1.5">
        <label
          htmlFor="register-email"
          className="block text-xs font-semibold text-[#0f2544]"
        >
          Email
        </label>
        <div className="relative">
          <Mail
            className="pointer-events-none absolute top-1/2 left-3.5 h-[18px] w-[18px] -translate-y-1/2 text-[#7386a3]"
            aria-hidden="true"
          />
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
            className={`h-11 w-full rounded-xl border bg-[#f3f6fd] pr-4 pl-11 text-sm text-[#0f2544] placeholder-[#8b9bb4] transition focus:bg-white focus:outline-none focus:ring-4 ${
              fieldErrors.email
                ? "border-[#e06b53] focus:border-[#d14d35] focus:ring-[#e06b53]/15"
                : "border-[#dce5f7] hover:border-[#bfd0f2] focus:border-[#1246c8] focus:ring-[#1246c8]/12"
            }`}
          />
        </div>
        {fieldErrors.email && (
          <p
            role="alert"
            className="flex items-center gap-1.5 text-xs text-[#c23f28]"
          >
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fieldErrors.email}</span>
          </p>
        )}
      </div>

      {/* Password */}
      <div className="space-y-1.5">
        <label
          htmlFor="register-password"
          className="block text-xs font-semibold text-[#0f2544]"
        >
          Password
        </label>
        <div className="relative">
          <Lock
            className="pointer-events-none absolute top-1/2 left-3.5 h-[18px] w-[18px] -translate-y-1/2 text-[#7386a3]"
            aria-hidden="true"
          />
          <input
            id="register-password"
            name="password"
            type={showPassword ? "text" : "password"}
            autoComplete="new-password"
            placeholder="Create a password"
            value={password}
            onChange={(e) => {
              setPassword(e.target.value);
              clearFieldError("password");
            }}
            aria-invalid={Boolean(fieldErrors.password)}
            className={`h-11 w-full rounded-xl border bg-[#f3f6fd] pr-12 pl-11 text-sm text-[#0f2544] placeholder-[#8b9bb4] transition focus:bg-white focus:outline-none focus:ring-4 ${
              fieldErrors.password
                ? "border-[#e06b53] focus:border-[#d14d35] focus:ring-[#e06b53]/15"
                : "border-[#dce5f7] hover:border-[#bfd0f2] focus:border-[#1246c8] focus:ring-[#1246c8]/12"
            }`}
          />
          <button
            type="button"
            onClick={() => setShowPassword((prev) => !prev)}
            aria-label={showPassword ? "Hide password" : "Show password"}
            aria-pressed={showPassword}
            className="absolute top-1/2 right-2 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-lg text-[#667996] transition hover:bg-[#e4ecfb] hover:text-[#1246c8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60"
          >
            {showPassword ? (
              <EyeOff className="h-[18px] w-[18px]" aria-hidden="true" />
            ) : (
              <Eye className="h-[18px] w-[18px]" aria-hidden="true" />
            )}
          </button>
        </div>

        {password.length > 0 && (
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-[#5a6b84]">Password strength</span>
              <span className={`font-semibold ${strengthTextColor}`}>
                {strength.label}
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1.5" aria-hidden="true">
              {[1, 2, 3, 4].map((segment) => (
                <span
                  key={segment}
                  className={`h-1.5 rounded-full transition-all duration-300 ${
                    strength.score >= segment
                      ? strengthBarColor
                      : "bg-[#e3ebfa]"
                  }`}
                />
              ))}
            </div>
            <ul className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
              {[
                { ok: strength.checks.length, text: "8+ characters" },
                { ok: strength.checks.uppercase, text: "Uppercase letter" },
                { ok: strength.checks.number, text: "One number" },
                { ok: strength.checks.symbol, text: "One symbol" },
              ].map((item) => (
                <li
                  key={item.text}
                  className={`flex items-center gap-1.5 ${
                    item.ok ? "text-[#167e46]" : "text-[#7386a3]"
                  }`}
                >
                  <CheckCircle2
                    className={`h-3 w-3 shrink-0 ${
                      item.ok ? "opacity-100" : "opacity-40"
                    }`}
                    aria-hidden="true"
                  />
                  <span>{item.text}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {fieldErrors.password && (
          <p
            role="alert"
            className="flex items-center gap-1.5 text-xs text-[#c23f28]"
          >
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fieldErrors.password}</span>
          </p>
        )}
      </div>

      {/* Confirm Password */}
      <div className="space-y-1.5">
        <label
          htmlFor="register-confirm-password"
          className="block text-xs font-semibold text-[#0f2544]"
        >
          Confirm password
        </label>
        <div className="relative">
          <Lock
            className="pointer-events-none absolute top-1/2 left-3.5 h-[18px] w-[18px] -translate-y-1/2 text-[#7386a3]"
            aria-hidden="true"
          />
          <input
            id="register-confirm-password"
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
            className={`h-11 w-full rounded-xl border bg-[#f3f6fd] pr-12 pl-11 text-sm text-[#0f2544] placeholder-[#8b9bb4] transition focus:bg-white focus:outline-none focus:ring-4 ${
              fieldErrors.confirmPassword
                ? "border-[#e06b53] focus:border-[#d14d35] focus:ring-[#e06b53]/15"
                : passwordsMatch
                  ? "border-[#1e9e5a] focus:border-[#1e9e5a] focus:ring-[#1e9e5a]/15"
                  : "border-[#dce5f7] hover:border-[#bfd0f2] focus:border-[#1246c8] focus:ring-[#1246c8]/12"
            }`}
          />
          <button
            type="button"
            onClick={() => setShowConfirmPassword((prev) => !prev)}
            aria-label={
              showConfirmPassword
                ? "Hide confirm password"
                : "Show confirm password"
            }
            aria-pressed={showConfirmPassword}
            className="absolute top-1/2 right-2 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-lg text-[#667996] transition hover:bg-[#e4ecfb] hover:text-[#1246c8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60"
          >
            {showConfirmPassword ? (
              <EyeOff className="h-[18px] w-[18px]" aria-hidden="true" />
            ) : (
              <Eye className="h-[18px] w-[18px]" aria-hidden="true" />
            )}
          </button>
        </div>
        {passwordsMatch && !fieldErrors.confirmPassword && (
          <p className="flex items-center gap-1.5 text-xs text-[#167e46]">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Passwords match</span>
          </p>
        )}
        {fieldErrors.confirmPassword && (
          <p
            role="alert"
            className="flex items-center gap-1.5 text-xs text-[#c23f28]"
          >
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fieldErrors.confirmPassword}</span>
          </p>
        )}
      </div>

      {/* Consent */}
      <div className="space-y-1 pt-0.5">
        <label className="group flex cursor-pointer items-start gap-2.5 select-none">
          <span className="relative mt-0.5 flex h-[18px] w-[18px] shrink-0 items-center justify-center">
            <input
              type="checkbox"
              checked={acceptedConsent}
              onChange={(e) => {
                setAcceptedConsent(e.target.checked);
                clearFieldError("acceptedConsent");
              }}
              aria-invalid={Boolean(fieldErrors.acceptedConsent)}
              className={`peer h-[18px] w-[18px] cursor-pointer appearance-none rounded-md border bg-[#f3f6fd] transition checked:border-[#1246c8] checked:bg-[#1246c8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 focus-visible:ring-offset-2 ${
                fieldErrors.acceptedConsent
                  ? "border-[#e06b53]"
                  : "border-[#c5d4ee]"
              }`}
            />
            <Check
              className="pointer-events-none absolute h-3 w-3 text-white opacity-0 transition peer-checked:opacity-100"
              strokeWidth={3}
              aria-hidden="true"
            />
          </span>
          <span className="text-xs leading-relaxed text-[#4f6079] transition group-hover:text-[#0f2544]">
            I understand this app is for information only and does not replace a
            doctor.
          </span>
        </label>
        {fieldErrors.acceptedConsent && (
          <p
            role="alert"
            className="flex items-center gap-1.5 text-xs text-[#c23f28]"
          >
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fieldErrors.acceptedConsent}</span>
          </p>
        )}
      </div>

      {/* Submit */}
      <button
        type="submit"
        disabled={isSubmitting}
        className="group mt-1 flex h-12 w-full items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-5 text-sm font-semibold text-white shadow-md shadow-[#1246c8]/25 transition hover:bg-[#0e38a4] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8] focus-visible:ring-offset-2 active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-70"
      >
        {isSubmitting ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            <span>Creating account…</span>
          </>
        ) : (
          <>
            <span>Create account</span>
            <ArrowRight
              className="h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5"
              aria-hidden="true"
            />
          </>
        )}
      </button>

      <p className="pt-1.5 text-center text-xs text-[#5a6b84]">
        Already have an account?{" "}
        <Link
          href="/login"
          className="font-semibold text-[#1246c8] underline-offset-4 transition hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60"
        >
          Sign in
        </Link>
      </p>
    </form>
  );
}
