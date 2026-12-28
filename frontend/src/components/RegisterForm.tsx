"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import Link from "next/link";
import {
  AlertCircle,
  Check,
  LockKeyhole,
  Stethoscope,
  UserRound,
  Mail,
} from "lucide-react";
import { evaluatePasswordStrength } from "@/lib/validation";

import { AuthHeading, AuthField, AuthSubmit, AuthSwitch } from "./AuthFields";

interface FieldErrors {
  specialty?: string;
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

export function RegisterForm({ doctor = false }: { doctor?: boolean }) {
  const prefix = doctor ? "doctor-" : "";
  const [specialty, setSpecialty] = useState("");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [acceptedConsent, setAcceptedConsent] = useState(false);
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
      1000,
    );
    return () => clearInterval(timer);
  }, [resendCooldown]);

  const strength = useMemo(
    () => evaluatePasswordStrength(password),
    [password],
  );
  function clearFieldError(field: keyof FieldErrors) {
    setFieldErrors((prev) =>
      prev[field] ? { ...prev, [field]: undefined } : prev,
    );
  }

  function validateClient(): boolean {
    const errors: FieldErrors = {};
    if (fullName.trim().length < 2) {
      errors.fullName = "Enter your full name (at least 2 characters).";
    }
    if (doctor && specialty.trim().length < 2)
      errors.specialty = "Enter your medical specialty.";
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
          ...(doctor ? { portal: "doctor", specialty: specialty.trim() } : {}),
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
          data.error ?? "Unable to create your account. Check your details.",
        );
        return;
      }

      setPassword("");
      setConfirmPassword("");
      setSent({
        email: normalizedEmail,
        maskedEmail: data.maskedEmail ?? normalizedEmail,
        deliveredVia:
          data.deliveredVia === "dev_console" ? "dev_console" : "smtp",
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
        data.message ?? "A new activation link has been sent to your inbox.",
      );
      if (data.devPreviewUrl) {
        setSent((prev) =>
          prev ? { ...prev, devPreviewUrl: data.devPreviewUrl } : prev,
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
      <div className="auth-form">
        <div role="status" className="auth-heading">
          <p className="auth-step">
            <Mail size={18} />
            Email activation
          </p>
          <h1>Check your email</h1>
          <p>
            Open the activation link sent to <strong>{sent.maskedEmail}</strong>{" "}
            within 24 hours. Check your spam folder if it hasn’t arrived.
          </p>
          {doctor && (
            <p>
              After signing in, open Appointments to submit your professional
              credentials for review.
            </p>
          )}
        </div>
        {sent.devPreviewUrl && (
          <a className="break-all underline" href={sent.devPreviewUrl}>
            Local activation preview
          </a>
        )}
        {resendNotice && (
          <p className="auth-notice" role="status">
            {resendNotice}
          </p>
        )}
        {formError && (
          <p className="auth-notice" role="alert">
            {formError}
          </p>
        )}
        <Link
          className="auth-primary"
          href={doctor ? "/doctor/login" : "/login"}
        >
          Go to sign in
        </Link>
        <button
          type="button"
          className="auth-resend"
          disabled={resendCooldown > 0 || isResending}
          onClick={handleResendActivation}
        >
          {isResending
            ? "Sending…"
            : resendCooldown > 0
              ? "Resend activation email (" + resendCooldown + "s)"
              : "Resend activation email"}
        </button>
      </div>
    );
  }

  return (
    <form
      onSubmit={handleSubmit}
      noValidate
      className="auth-form auth-register"
    >
      <AuthHeading doctor={doctor} register />
      {formError && (
        <p className="auth-notice" role="alert">
          <AlertCircle size={18} />
          {formError}
        </p>
      )}
      <div className="auth-row">
        <AuthField
          id={prefix + "register-name"}
          name="fullName"
          label="Full name"
          icon={UserRound}
          autoComplete="name"
          maxLength={80}
          placeholder="Your full name"
          value={fullName}
          error={fieldErrors.fullName}
          onChange={(e) => {
            setFullName(e.target.value);
            clearFieldError("fullName");
          }}
        />
        {doctor && (
          <AuthField
            id={prefix + "register-specialty"}
            name="specialty"
            label="Specialty"
            icon={Stethoscope}
            maxLength={80}
            placeholder="Cardiology"
            value={specialty}
            error={fieldErrors.specialty}
            onChange={(e) => {
              setSpecialty(e.target.value);
              clearFieldError("specialty");
            }}
          />
        )}
      </div>
      <AuthField
        id={prefix + "register-email"}
        name="email"
        label="Email address"
        icon={Mail}
        type="email"
        autoComplete="email"
        inputMode="email"
        placeholder="you@example.com"
        value={email}
        error={fieldErrors.email}
        onChange={(e) => {
          setEmail(e.target.value);
          clearFieldError("email");
        }}
      />
      <div>
        <div className="auth-row">
          <AuthField
            id={prefix + "register-password"}
            name="password"
            label="Password"
            icon={LockKeyhole}
            type="password"
            autoComplete="new-password"
            placeholder="Create password"
            value={password}
            error={fieldErrors.password}
            aria-describedby={prefix + "password-rules"}
            onChange={(e) => {
              setPassword(e.target.value);
              clearFieldError("password");
              clearFieldError("confirmPassword");
            }}
          />
          <AuthField
            id={prefix + "register-confirm"}
            name="confirmPassword"
            label="Confirm password"
            icon={LockKeyhole}
            type="password"
            autoComplete="new-password"
            placeholder="Repeat password"
            value={confirmPassword}
            error={fieldErrors.confirmPassword}
            onChange={(e) => {
              setConfirmPassword(e.target.value);
              clearFieldError("confirmPassword");
            }}
          />
        </div>
        <ul className="auth-rules" id={prefix + "password-rules"}>
          {(
            [
              ["length", "8+ characters"],
              ["uppercase", "Uppercase"],
              ["number", "Number"],
              ["symbol", "Symbol"],
            ] as const
          ).map(([key, label]) => (
            <li key={key} data-met={strength.checks[key]}>
              {strength.checks[key] && (
                <>
                  <Check size={14} />
                  <span className="sr-only">Met </span>
                </>
              )}
              {label}
            </li>
          ))}
        </ul>
      </div>
      <div>
        <label className="auth-consent">
          <input
            type="checkbox"
            required
            checked={acceptedConsent}
            aria-invalid={!!fieldErrors.acceptedConsent}
            aria-describedby={
              fieldErrors.acceptedConsent ? prefix + "consent-error" : undefined
            }
            onChange={(e) => {
              setAcceptedConsent(e.target.checked);
              clearFieldError("acceptedConsent");
            }}
          />
          <span>
            I understand that Med-Predict is an academic demo for information
            only and does not provide medical advice.
          </span>
        </label>
        {fieldErrors.acceptedConsent && (
          <p className="auth-error" role="alert" id={prefix + "consent-error"}>
            {fieldErrors.acceptedConsent}
          </p>
        )}
      </div>
      <AuthSubmit
        busy={isSubmitting}
        label="Create account"
        pending="Creating account…"
      />
      <AuthSwitch doctor={doctor} register />
    </form>
  );
}
