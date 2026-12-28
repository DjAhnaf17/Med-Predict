import { Suspense } from "react";
import type { Metadata } from "next";
import { AuthShell } from "@/components/AuthShell";
import { ResetPasswordForm } from "@/components/ResetPasswordForm";

export const metadata: Metadata = {
  title: "Choose new password",
  description: "Set a new password for your Med-Predict account.",
};

export default function ResetPasswordPage() {
  return (
    <AuthShell
      mode="login"
      title="Choose a new password"
      subtitle="Pick a strong password to secure your account."
    >
      <Suspense
        fallback={
          <p className="text-sm text-slate-500">Loading reset form…</p>
        }
      >
        <ResetPasswordForm />
      </Suspense>
    </AuthShell>
  );
}
