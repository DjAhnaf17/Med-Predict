import { Suspense } from "react";
import type { Metadata } from "next";
import { AuthShell } from "@/components/AuthShell";
import { ActivateAccountClient } from "@/components/ActivateAccountClient";

export const metadata: Metadata = {
  title: "Activate account",
  description: "Confirm your email address to activate your Med-Predict account.",
};

export default function ActivatePage() {
  return (
    <AuthShell
      mode="login"
      title="Activate your account"
      subtitle="Verify your email address before signing in."
    >
      <Suspense
        fallback={
          <p className="text-sm text-slate-500">Loading activation details…</p>
        }
      >
        <ActivateAccountClient />
      </Suspense>
    </AuthShell>
  );
}
