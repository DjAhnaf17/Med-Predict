"use client";

import {
  useEffect,
  useRef,
  useState,
  type ClipboardEvent,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";

interface FieldErrors {
  email?: string;
  password?: string;
}

interface OtpChallenge {
  challengeId: string;
  maskedEmail: string;
  purpose: "LOGIN" | "VERIFY_EMAIL";
  deliveredVia: "smtp" | "dev_console";
  devPreviewOtp?: string;
}

export function LoginForm({ doctor = false }: { doctor?: boolean } = {}) {
  const searchParams = useSearchParams();
  const nextPath = searchParams.get("next");
  const safeNext =
    nextPath && /^\/(dashboard|doctor|admin|reports\/[A-Za-z0-9_-]+\/print)$/.test(nextPath)
      ? nextPath
      : doctor
        ? "/doctor"
        : "/dashboard";

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  useEffect(() => {
    function restore(event: PageTransitionEvent) {
      if (event.persisted) window.location.reload();
    }
    window.addEventListener("pageshow", restore);
    return () => window.removeEventListener("pageshow", restore);
  }, []);
  const [showPassword, setShowPassword] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [successNotice, setSuccessNotice] = useState<string | null>(() =>
    searchParams.get("registered") === "1"
      ? "Account created. Please check your email and sign in."
      : null
  );
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Step 2: 6-digit Email OTP (account activation or sign-in)
  const [challenge, setChallenge] = useState<OtpChallenge | null>(() => {
    const isActivate = searchParams.get("activate") === "1";
    const challengeId = searchParams.get("challengeId");
    const masked = searchParams.get("masked");
    if (isActivate && challengeId && masked) {
      return {
        challengeId,
        maskedEmail: masked,
        purpose: "VERIFY_EMAIL",
        deliveredVia:
          searchParams.get("via") === "dev_console" ? "dev_console" : "smtp",
        devPreviewOtp: searchParams.get("devOtp") ?? undefined,
      };
    }
    return null;
  });
  const [otpDigits, setOtpDigits] = useState<string[]>([
    "",
    "",
    "",
    "",
    "",
    "",
  ]);
  const [resendCooldown, setResendCooldown] = useState(30);
  const [isResending, setIsResending] = useState(false);
  const digitRefs = useRef<Array<HTMLInputElement | null>>([]);

  useEffect(() => {
    if (!challenge || resendCooldown <= 0) return;
    const timer = setInterval(() => {
      setResendCooldown((prev) => Math.max(0, prev - 1));
    }, 1000);
    return () => clearInterval(timer);
  }, [challenge, resendCooldown]);

  useEffect(() => {
    if (challenge) {
      digitRefs.current[0]?.focus();
    }
  }, [challenge]);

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

  async function handlePasswordSubmit(event: FormEvent<HTMLFormElement>) {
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
          doctor,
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

      if (data.otpRequired && data.challengeId) {
        setSuccessNotice(null);
        setPassword("");
        setOtpDigits(["", "", "", "", "", ""]);
        setResendCooldown(30);
        setChallenge({
          challengeId: data.challengeId,
          maskedEmail: data.maskedEmail ?? email,
          purpose: data.purpose === "VERIFY_EMAIL" ? "VERIFY_EMAIL" : "LOGIN",
          deliveredVia: data.deliveredVia ?? "dev_console",
          devPreviewOtp: data.devPreviewOtp,
        });
        return;
      }

      setFormError("Verification could not start. Please sign in again.");
    } catch {
      setFormError("Unable to reach the server. Please check your connection.");
    } finally {
      setIsSubmitting(false);
    }
  }

  function handleDigitChange(index: number, raw: string) {
    const cleaned = raw.replace(/\D/g, "");
    setFormError(null);

    if (!cleaned) {
      setOtpDigits((prev) => {
        const next = [...prev];
        next[index] = "";
        return next;
      });
      return;
    }

    const digit = cleaned[cleaned.length - 1];
    setOtpDigits((prev) => {
      const next = [...prev];
      next[index] = digit;
      return next;
    });

    if (index < 5) {
      digitRefs.current[index + 1]?.focus();
    }
  }

  function handleDigitKeyDown(index: number, e: KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Backspace" && !otpDigits[index] && index > 0) {
      digitRefs.current[index - 1]?.focus();
    }
  }

  function handlePaste(e: ClipboardEvent<HTMLDivElement>) {
    const pasted = e.clipboardData
      .getData("text")
      .replace(/\D/g, "")
      .slice(0, 6);
    if (!pasted) return;
    e.preventDefault();
    const next = ["", "", "", "", "", ""];
    for (let i = 0; i < pasted.length; i++) {
      next[i] = pasted[i];
    }
    setOtpDigits(next);
    setFormError(null);
    const focusIdx = Math.min(pasted.length, 5);
    digitRefs.current[focusIdx]?.focus();
  }

  async function handleOtpSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!challenge) return;
    setFormError(null);

    const code = otpDigits.join("");
    if (code.length !== 6) {
      setFormError("Enter all 6 digits of your verification code.");
      return;
    }

    setIsSubmitting(true);
    try {
      const res = await fetch("/api/auth/otp/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          challengeId: challenge.challengeId,
          code,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFormError(data.error ?? "Incorrect verification code.");
        return;
      }

      if (data.activated) {
        setChallenge(null);
        setOtpDigits(["", "", "", "", "", ""]);
        setPassword("");
        setFormError(null);
        setSuccessNotice(
          data.message ??
            "Account activated. Please sign in with your email and password."
        );
        window.history.replaceState(null, "", doctor ? "/doctor/login" : "/login");
        return;
      }

      window.location.replace(safeNext);
    } catch {
      setFormError("Unable to verify code. Please try again.");
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleResend() {
    if (!challenge || resendCooldown > 0 || isResending) return;
    setFormError(null);
    setIsResending(true);
    try {
      const res = await fetch("/api/auth/otp/resend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ challengeId: challenge.challengeId }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFormError(data.error ?? "Could not resend code.");
        return;
      }
      setChallenge((prev) =>
        prev
          ? {
              ...prev,
              challengeId: data.challengeId,
              deliveredVia: data.deliveredVia ?? prev.deliveredVia,
              devPreviewOtp: data.devPreviewOtp,
            }
          : null
      );
      setOtpDigits(["", "", "", "", "", ""]);
      setResendCooldown(30);
      digitRefs.current[0]?.focus();
    } catch {
      setFormError("Unable to resend code right now.");
    } finally {
      setIsResending(false);
    }
  }

  if (challenge) {
    return (
      <form onSubmit={handleOtpSubmit} noValidate className="space-y-5">
        <div className="rounded-xl border border-[#cfe0fb] bg-[#eff4ff] p-3.5 text-xs text-[#234375]">
          <div className="flex items-start gap-2.5">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-[#1246c8]" />
            <div>
              <p className="font-semibold text-[#0f2544]">
                {challenge.purpose === "VERIFY_EMAIL"
                  ? "Activate your account"
                  : "Enter the 6-digit code"}
              </p>
              <p className="mt-0.5 text-[#4a5d79]">
                {challenge.purpose === "VERIFY_EMAIL"
                  ? challenge.deliveredVia === "smtp"
                    ? `Account created! Enter the 6-digit activation code sent to ${challenge.maskedEmail}.`
                    : `Account created! Local demo activation code generated for ${challenge.maskedEmail}.`
                  : challenge.deliveredVia === "smtp"
                    ? `We sent a code to ${challenge.maskedEmail}.`
                    : `Local demo mode: code generated for ${challenge.maskedEmail} (expires in 5 min).`}
              </p>
            </div>
          </div>
        </div>

        {challenge.devPreviewOtp && (
          <div className="rounded-xl border border-dashed border-[#f2b73b] bg-[#fef9ed] px-3.5 py-2.5 text-center text-xs text-[#8f6007]">
            <p className="font-medium">
              Dev preview code (add Gmail SMTP in <code>frontend/.env</code> for
              real email):
            </p>
            <p className="mt-1 font-mono text-lg font-bold tracking-[0.3em] text-[#0f2544]">
              {challenge.devPreviewOtp}
            </p>
          </div>
        )}

        {successNotice && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-[#b9e7cd] bg-[#e9f8ef] px-3.5 py-3 text-sm text-[#146c3e]"
        >
          <CheckCircle2
            className="mt-0.5 h-4 w-4 shrink-0 text-[#1e9e5a]"
            aria-hidden="true"
          />
          <span>{successNotice}</span>
        </div>
      )}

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

        <div
          onPaste={handlePaste}
          className="grid grid-cols-6 gap-2 sm:gap-2.5"
          role="group"
          aria-label="6-digit verification code"
        >
          {otpDigits.map((digit, index) => (
            <input
              key={index}
              ref={(el) => {
                digitRefs.current[index] = el;
              }}
              type="text"
              inputMode="numeric"
              maxLength={1}
              autoComplete={index === 0 ? "one-time-code" : "off"}
              aria-label={`Digit ${index + 1}`}
              value={digit}
              onChange={(e) => handleDigitChange(index, e.target.value)}
              onKeyDown={(e) => handleDigitKeyDown(index, e)}
              className="h-12 w-full rounded-xl border border-[#dce5f7] bg-[#f3f6fd] text-center font-mono text-lg font-bold text-[#0f2544] transition focus:border-[#1246c8] focus:bg-white focus:outline-none focus:ring-4 focus:ring-[#1246c8]/15 sm:h-14"
            />
          ))}
        </div>

        <button
          type="submit"
          disabled={isSubmitting}
          className="group flex h-12 w-full items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-5 text-sm font-semibold text-white shadow-md shadow-[#1246c8]/25 transition hover:bg-[#0e38a4] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8] focus-visible:ring-offset-2 disabled:opacity-70"
        >
          {isSubmitting ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              <span>
                {challenge.purpose === "VERIFY_EMAIL"
                  ? "Activating…"
                  : "Verifying…"}
              </span>
            </>
          ) : (
            <>
              <span>
                {challenge.purpose === "VERIFY_EMAIL"
                  ? "Activate Account"
                  : "Verify & Sign in"}
              </span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </>
          )}
        </button>

        <div className="flex items-center justify-between pt-1 text-xs">
          <button
            type="button"
            onClick={() => {
              setChallenge(null);
              setFormError(null);
            }}
            className="inline-flex items-center gap-1 font-medium text-[#5a6b84] hover:text-[#0f2544]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Back</span>
          </button>

          <button
            type="button"
            disabled={resendCooldown > 0 || isResending}
            onClick={handleResend}
            className="inline-flex items-center gap-1 font-semibold text-[#1246c8] hover:underline disabled:cursor-not-allowed disabled:text-[#8b9bb4] disabled:no-underline"
          >
            <RefreshCw
              className={`h-3 w-3 ${isResending ? "animate-spin" : ""}`}
            />
            <span>
              {resendCooldown > 0
                ? `Resend in ${resendCooldown}s`
                : "Resend code"}
            </span>
          </button>
        </div>
      </form>
    );
  }

  return (
    <form
      onSubmit={handlePasswordSubmit}
      noValidate
      autoComplete="off"
      className="space-y-4"
    >
      {successNotice && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-[#b9e7cd] bg-[#e9f8ef] px-3.5 py-3 text-sm text-[#146c3e]"
        >
          <CheckCircle2
            className="mt-0.5 h-4 w-4 shrink-0 text-[#1e9e5a]"
            aria-hidden="true"
          />
          <span>{successNotice}</span>
        </div>
      )}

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

      {searchParams.get("registered")==="1" && <p role="status" className="rounded-xl bg-blue-50 px-3 py-2 text-sm text-blue-900">Account created. Sign in to verify your email.</p>}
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
            autoComplete="off"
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
            autoComplete="new-password"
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

      <p className="text-xs leading-5 text-slate-600">
        Each sign-in requires your password and a new email code.
      </p>

      {/* Primary Button */}
      <button
        type="submit"
        disabled={isSubmitting}
        className="group mt-1 flex h-12 w-full items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-5 text-sm font-semibold text-white shadow-md shadow-[#1246c8]/25 transition hover:bg-[#0e38a4] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8] focus-visible:ring-offset-2 active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-70"
      >
        {isSubmitting ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            <span>Sending code…</span>
          </>
        ) : (
          <>
            <span>Continue</span>
            <ArrowRight
              className="h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5"
              aria-hidden="true"
            />
          </>
        )}
      </button>

      <Link href={doctor ? "/login" : "/doctor/login"} className="block text-center text-sm font-semibold text-[#1246c8]">
        {doctor ? "Patient sign in" : "Doctor sign in"}
      </Link>
      {!doctor && (
      <p className="pt-2 text-center text-xs text-[#5a6b84]">
        Don&apos;t have an account?{" "}
        <Link
          href="/register"
          className="font-semibold text-[#1246c8] underline-offset-4 transition hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60"
        >
          Sign up
        </Link>
      </p>)}
    </form>
  );
}
