import { Suspense } from "react";
import type { Metadata } from "next";
import { AuthShell } from "@/components/AuthShell";
import { ForgotPasswordForm } from "@/components/ForgotPasswordForm";

export const metadata: Metadata = {
  title: "Forgot password",
  description: "Request a single-use password reset link for your Med-Predict account.",
};

export default function ForgotPasswordPage() {
  return (
    <AuthShell
      title="Reset your password"
      subtitle="Enter your email and we’ll send a single-use reset link."
    >
      <Suspense fallback={<p>Loading…</p>}><ForgotPasswordForm /></Suspense>
    </AuthShell>
  );
}
