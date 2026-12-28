"use client";

import {
  useEffect,
  useRef,
  useState,
  type ClipboardEvent,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { AuthHeading, AuthField, AuthSubmit, AuthSwitch } from "./AuthFields";
import { useSearchParams } from "next/navigation";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  LockKeyhole,
  Mail,
  RefreshCw,
} from "lucide-react";

interface FieldErrors {
  email?: string;
  password?: string;
}

interface OtpChallenge {
  challengeId: string;
  maskedEmail: string;
  deliveredVia: "smtp" | "dev_console";
  devPreviewOtp?: string;
}

export function LoginForm({ doctor = false }: { doctor?: boolean } = {}) {
  const prefix = doctor ? "doctor-" : "";
  const searchParams = useSearchParams();
  const nextPath = searchParams.get("next");
  const safeNext =
    nextPath &&
    /^\/(dashboard|doctor|admin|reports\/[A-Za-z0-9_-]+\/print)$/.test(nextPath)
      ? nextPath
      : doctor
        ? "/doctor"
        : "/dashboard";

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [needsActivation, setNeedsActivation] = useState(false);
  const [resendingActivation, setResendingActivation] = useState(false);
  const [successNotice, setSuccessNotice] = useState<string | null>(() => {
    if (searchParams.get("reset") === "1") {
      return "Your password has been updated. Sign in with your new password.";
    }
    if (searchParams.get("activated") === "1") {
      return "Your account is active. You can sign in now.";
    }
    if (searchParams.get("registered") === "1") {
      return "Account created. Open the activation link in your email before signing in.";
    }
    return null;
  });
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Step 2: 6-digit login OTP (after email is already activated)
  const [challenge, setChallenge] = useState<OtpChallenge | null>(null);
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
    function restore(event: PageTransitionEvent) {
      if (event.persisted) window.location.reload();
    }
    window.addEventListener("pageshow", restore);
    return () => window.removeEventListener("pageshow", restore);
  }, []);

  useEffect(() => {
    if (!challenge || resendCooldown <= 0) return;
    const timer = setInterval(() => {
      setResendCooldown((prev) => Math.max(0, prev - 1));
    }, 1000);
    return () => clearInterval(timer);
  }, [challenge, resendCooldown]);

  useEffect(() => {
    if (challenge) digitRefs.current[0]?.focus();
  }, [challenge]);

  function validateClient(): boolean {
    const errors: FieldErrors = {};
    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      errors.email = "Email is required.";
    } else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail)) {
      errors.email = "Enter a valid email address.";
    }
    if (!password) errors.password = "Password is required.";
    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  }

  async function handlePasswordSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFormError(null);
    setNeedsActivation(false);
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
        if (data.activationRequired) {
          setNeedsActivation(true);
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
          deliveredVia: data.deliveredVia ?? "dev_console",
          devPreviewOtp: data.devPreviewOtp,
        });
        return;
      }

      setFormError("Sign-in could not continue. Please try again.");
    } catch {
      setFormError("Unable to reach the server. Check your connection.");
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleResendActivationLink() {
    if (!email.trim() || resendingActivation) return;
    setResendingActivation(true);
    setFormError(null);
    try {
      const res = await fetch("/api/auth/activation/resend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: email.trim() }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFormError(data.error ?? "Could not send activation email.");
        return;
      }
      setNeedsActivation(false);
      setSuccessNotice(
        data.message ??
          "If an unverified account exists for that email, we’ve sent a new activation link.",
      );
    } catch {
      setFormError("Could not reach the server. Please try again.");
    } finally {
      setResendingActivation(false);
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
    if (cleaned.length === 6) {
      setOtpDigits(cleaned.split(""));
      digitRefs.current[5]?.focus();
      return;
    }
    const digit = cleaned[cleaned.length - 1];
    setOtpDigits((prev) => {
      const next = [...prev];
      next[index] = digit;
      return next;
    });
    if (index < 5) digitRefs.current[index + 1]?.focus();
  }

  function handleDigitKeyDown(
    index: number,
    e: KeyboardEvent<HTMLInputElement>,
  ) {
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
    for (let i = 0; i < pasted.length; i++) next[i] = pasted[i];
    setOtpDigits(next);
    setFormError(null);
    digitRefs.current[Math.min(pasted.length, 5)]?.focus();
  }

  async function handleOtpSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!challenge) return;
    setFormError(null);

    const code = otpDigits.join("");
    if (code.length !== 6) {
      setFormError("Enter all 6 digits of your sign-in code.");
      return;
    }

    setIsSubmitting(true);
    try {
      const res = await fetch("/api/auth/otp/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ challengeId: challenge.challengeId, code }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setFormError(data.error ?? "Incorrect sign-in code.");
        return;
      }
      window.location.replace(safeNext);
    } catch {
      setFormError("Unable to verify code. Please try again.");
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleResendOtp() {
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
          : null,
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
      <form onSubmit={handleOtpSubmit} noValidate className="auth-form">
        <div className="auth-heading">
          <p className="auth-step">
            <Mail size={18} />
            {doctor ? "Doctor" : "Patient"} sign in
          </p>
          <h1>Check your email</h1>
          <p>
            Enter the 6-digit code for <strong>{challenge.maskedEmail}</strong>.
          </p>
        </div>
        {challenge.devPreviewOtp && (
          <div className="rounded-lg border border-dashed border-amber-400 bg-amber-50 p-3 text-center text-xs text-amber-900">
            <p className="font-medium">Dev preview code:</p>
            <p className="mt-1 font-mono text-lg font-bold tracking-[0.28em] text-[#0f2544]">
              {challenge.devPreviewOtp}
            </p>
          </div>
        )}

        {formError && (
          <div role="alert" className="auth-notice">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            <span>{formError}</span>
          </div>
        )}

        <div
          onPaste={handlePaste}
          className="auth-code"
          role="group"
          aria-label="6-digit sign-in code"
        >
          {otpDigits.map((digit, index) => (
            <input
              key={index}
              ref={(el) => {
                digitRefs.current[index] = el;
              }}
              type="text"
              inputMode="numeric"
              autoComplete={index === 0 ? "one-time-code" : "off"}
              maxLength={index === 0 ? 6 : 1}
              value={digit}
              onChange={(e) => handleDigitChange(index, e.target.value)}
              onKeyDown={(e) => handleDigitKeyDown(index, e)}
              aria-label={`Digit ${index + 1}`}
            />
          ))}
        </div>
        <AuthSubmit
          busy={isSubmitting}
          label="Verify and sign in"
          pending="Verifying…"
        />
        <div className="auth-code-actions">
          <button
            type="button"
            onClick={() => {
              setChallenge(null);
              setOtpDigits(["", "", "", "", "", ""]);
              setFormError(null);
            }}
            className="inline-flex items-center gap-1 hover:text-[#0f2544]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Back</span>
          </button>
          <button
            type="button"
            disabled={resendCooldown > 0 || isResending}
            onClick={handleResendOtp}
            className="inline-flex items-center gap-1 font-medium text-[#1246c8] disabled:text-slate-400"
          >
            <RefreshCw className="h-3.5 w-3.5" />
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
    <form onSubmit={handlePasswordSubmit} noValidate className="auth-form">
      <AuthHeading doctor={doctor} />
      {successNotice && (
        <div role="status" className="auth-notice">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          <span>{successNotice}</span>
        </div>
      )}

      {formError && (
        <div role="alert" aria-live="assertive" className="auth-notice">
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            <span>{formError}</span>
          </div>
          {needsActivation && (
            <button
              type="button"
              disabled={resendingActivation}
              onClick={handleResendActivationLink}
              className="ml-6 text-xs font-semibold text-[#1246c8] underline hover:text-[#0e38a4] disabled:opacity-50"
            >
              {resendingActivation
                ? "Sending activation link…"
                : "Resend activation link"}
            </button>
          )}
        </div>
      )}

      <AuthField
        id={prefix + "login-email"}
        label="Email address"
        icon={Mail}
        name="email"
        type="email"
        autoComplete="username"
        inputMode="email"
        placeholder="you@example.com"
        value={email}
        error={fieldErrors.email}
        onChange={(e) => {
          setEmail(e.target.value);
          setFieldErrors((prev) => ({ ...prev, email: undefined }));
          setNeedsActivation(false);
        }}
      />
      <AuthField
        id={prefix + "login-password"}
        label="Password"
        icon={LockKeyhole}
        name="password"
        type="password"
        autoComplete="current-password"
        placeholder="Enter your password"
        value={password}
        recovery={
          doctor ? "/forgot-password?portal=doctor" : "/forgot-password"
        }
        error={fieldErrors.password}
        onChange={(e) => {
          setPassword(e.target.value);
          setFieldErrors((prev) => ({ ...prev, password: undefined }));
        }}
      />
      <AuthSubmit
        busy={isSubmitting}
        label="Continue"
        pending="Checking account…"
      />
      <AuthSwitch doctor={doctor} />
    </form>
  );
}
