"use client";

import Link from "next/link";
import { useState, type ComponentProps } from "react";
import {
  ArrowRight,
  Eye,
  EyeOff,
  Loader2,
  Stethoscope,
  UserRound,
  type LucideIcon,
} from "lucide-react";

export function AuthHeading({
  doctor,
  register = false,
}: {
  doctor: boolean;
  register?: boolean;
}) {
  const path = register ? "/register" : "/login";
  const role = doctor ? "Doctor" : "Patient";
  return (
    <>
      <nav aria-label="Account type" className="auth-roles">
        <Link href={path} aria-current={!doctor ? "page" : undefined}>
          <UserRound size={18} />
          Patient
        </Link>
        <Link
          href={"/doctor" + path}
          aria-current={doctor ? "page" : undefined}
        >
          <Stethoscope size={18} />
          Doctor
        </Link>
      </nav>
      <div className="auth-heading">
        <h1>
          {role} {register ? "registration" : "sign in"}
        </h1>
        <p>
          {!register
            ? "Enter your details to get a sign-in code by email."
            : doctor
              ? "After sign-in, submit your credentials in Appointments. Approval is required before accepting visits."
              : "Create an account to track symptoms and request visits."}
        </p>
      </div>
    </>
  );
}

type FieldProps = ComponentProps<"input"> & {
  id: string;
  label: string;
  icon: LucideIcon;
  error?: string;
  recovery?: string;
};
export function AuthField({
  id,
  label,
  icon: Icon,
  error,
  recovery,
  type,
  ...props
}: FieldProps) {
  const [visible, setVisible] = useState(false);
  const password = type === "password";
  return (
    <div className="auth-field">
      <div>
        <label htmlFor={id}>{label}</label>
        {recovery && <Link href={recovery}>Forgot password?</Link>}
      </div>
      <div className="auth-input">
        <Icon size={18} aria-hidden="true" />
        <input
          {...props}
          id={id}
          type={password && visible ? "text" : type}
          required
          aria-invalid={!!error}
          aria-describedby={error ? id + "-error" : props["aria-describedby"]}
        />
        {password && (
          <button
            type="button"
            aria-label={(visible ? "Hide " : "Show ") + label.toLowerCase()}
            onClick={() => setVisible(!visible)}
          >
            {visible ? <EyeOff size={18} /> : <Eye size={18} />}
          </button>
        )}
      </div>
      {error && (
        <p className="auth-error" role="alert" id={id + "-error"}>
          {error}
        </p>
      )}
    </div>
  );
}

export function AuthSubmit({
  busy,
  label,
  pending,
}: {
  busy: boolean;
  label: string;
  pending: string;
}) {
  return (
    <button className="auth-primary" type="submit" disabled={busy}>
      {busy ? (
        <>
          <Loader2 size={18} className="animate-spin" />
          {pending}
        </>
      ) : (
        <>
          {label}
          <ArrowRight size={18} />
        </>
      )}
    </button>
  );
}

export function AuthSwitch({
  doctor,
  register = false,
}: {
  doctor: boolean;
  register?: boolean;
}) {
  const prefix = doctor ? "/doctor" : "";
  return (
    <p className="auth-switch">
      {register ? "Already have an account?" : "New to Med-Predict?"}{" "}
      <Link href={prefix + (register ? "/login" : "/register")}>
        {register ? "Sign in" : "Create account"}
      </Link>
    </p>
  );
}
