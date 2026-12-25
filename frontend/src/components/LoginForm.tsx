"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  AlertCircle,
  ArrowRight,
  Check,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
} from "lucide-react";

interface FieldErrors {
  email?: string;
  password?: string;
}

export function LoginForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const nextPath = searchParams.get("next");
  const safeNext =
    nextPath && nextPath.startsWith("/") && !nextPath.startsWith("//")
      ? nextPath
      : "/dashboard";

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [rememberMe, setRememberMe] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  function validateClient(): boolean {
    const errors: FieldErrors = {};
    const trimmedEmail = email.trim();

    if (!trimmedEmail) {
      errors.email = "Email is required.";
    } else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail)) {
      errors.email = "Enter a valid email address.";
    }

    if (!password) {
      errors.password = "Password is required.";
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
      const response = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: email.trim(),
          password,
          rememberMe,
        }),
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        if (data.fieldErrors && typeof data.fieldErrors === "object") {
          setFieldErrors(data.fieldErrors);
        }
        setFormError(data.error ?? "Invalid email or password.");
        return;
      }

      router.replace(safeNext);
      router.refresh();
    } catch {
      setFormError("Unable to reach the server. Please check your connection.");
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} noValidate className="space-y-4">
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

      {/* Email Field */}
      <div className="space-y-1.5">
        <label
          htmlFor="login-email"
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
            id="login-email"
            name="email"
            type="email"
            autoComplete="email"
            inputMode="email"
            placeholder="you@example.com"
            value={email}
            onChange={(e) => {
              setEmail(e.target.value);
              if (fieldErrors.email) {
                setFieldErrors((prev) => ({ ...prev, email: undefined }));
              }
            }}
            aria-invalid={Boolean(fieldErrors.email)}
            aria-describedby={fieldErrors.email ? "login-email-error" : undefined}
            className={`h-11 w-full rounded-xl border bg-[#f3f6fd] pr-4 pl-11 text-sm text-[#0f2544] placeholder-[#8b9bb4] transition focus:bg-white focus:outline-none focus:ring-4 sm:h-12 ${
              fieldErrors.email
                ? "border-[#e06b53] focus:border-[#d14d35] focus:ring-[#e06b53]/15"
                : "border-[#dce5f7] hover:border-[#bfd0f2] focus:border-[#1246c8] focus:ring-[#1246c8]/12"
            }`}
          />
        </div>
        {fieldErrors.email && (
          <p
            id="login-email-error"
            role="alert"
            className="flex items-center gap-1.5 text-xs text-[#c23f28]"
          >
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fieldErrors.email}</span>
          </p>
        )}
      </div>

      {/* Password Field */}
      <div className="space-y-1.5">
        <label
          htmlFor="login-password"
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
            id="login-password"
            name="password"
            type={showPassword ? "text" : "password"}
            autoComplete="current-password"
            placeholder="Enter your password"
            value={password}
            onChange={(e) => {
              setPassword(e.target.value);
              if (fieldErrors.password) {
                setFieldErrors((prev) => ({ ...prev, password: undefined }));
              }
            }}
            aria-invalid={Boolean(fieldErrors.password)}
            aria-describedby={
              fieldErrors.password ? "login-password-error" : undefined
            }
            className={`h-11 w-full rounded-xl border bg-[#f3f6fd] pr-12 pl-11 text-sm text-[#0f2544] placeholder-[#8b9bb4] transition focus:bg-white focus:outline-none focus:ring-4 sm:h-12 ${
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
        {fieldErrors.password && (
          <p
            id="login-password-error"
            role="alert"
            className="flex items-center gap-1.5 text-xs text-[#c23f28]"
          >
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fieldErrors.password}</span>
          </p>
        )}
      </div>

      {/* Keep me signed in */}
      <div className="pt-0.5">
        <label className="group inline-flex cursor-pointer items-center gap-2.5 select-none">
          <span className="relative flex h-[18px] w-[18px] shrink-0 items-center justify-center">
            <input
              type="checkbox"
              checked={rememberMe}
              onChange={(e) => setRememberMe(e.target.checked)}
              className="peer h-[18px] w-[18px] cursor-pointer appearance-none rounded-md border border-[#c5d4ee] bg-[#f3f6fd] transition checked:border-[#1246c8] checked:bg-[#1246c8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 focus-visible:ring-offset-2"
            />
            <Check
              className="pointer-events-none absolute h-3 w-3 text-white opacity-0 transition peer-checked:opacity-100"
              strokeWidth={3}
              aria-hidden="true"
            />
          </span>
          <span className="text-xs font-medium text-[#4f6079] transition group-hover:text-[#0f2544]">
            Keep me signed in
          </span>
        </label>
      </div>

      {/* Primary Button */}
      <button
        type="submit"
        disabled={isSubmitting}
        className="group mt-1 flex h-12 w-full items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-5 text-sm font-semibold text-white shadow-md shadow-[#1246c8]/25 transition hover:bg-[#0e38a4] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8] focus-visible:ring-offset-2 active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-70"
      >
        {isSubmitting ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            <span>Signing in…</span>
          </>
        ) : (
          <>
            <span>Sign in</span>
            <ArrowRight
              className="h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5"
              aria-hidden="true"
            />
          </>
        )}
      </button>

      {/* Switch Link */}
      <p className="pt-2 text-center text-xs text-[#5a6b84]">
        Don&apos;t have an account?{" "}
        <Link
          href="/register"
          className="font-semibold text-[#1246c8] underline-offset-4 transition hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60"
        >
          Sign up
        </Link>
      </p>
    </form>
  );
}
