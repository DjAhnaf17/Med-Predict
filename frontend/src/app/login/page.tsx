import { Suspense } from "react";
import type { Metadata } from "next";
import { AuthShell } from "@/components/AuthShell";
import { LoginForm } from "@/components/LoginForm";

export const metadata: Metadata = {
  title: "Sign In",
  description: "Sign in to your Med-Predict patient account with email and password.",
};

function LoginFormSkeleton() {
  return (
    <div className="space-y-4" aria-hidden="true">
      <div className="space-y-2">
        <div className="h-3 w-16 rounded bg-[#e5ecfa]" />
        <div className="h-12 w-full rounded-xl bg-[#f3f6fd]" />
      </div>
      <div className="space-y-2">
        <div className="h-3 w-20 rounded bg-[#e5ecfa]" />
        <div className="h-12 w-full rounded-xl bg-[#f3f6fd]" />
      </div>
      <div className="h-12 w-full rounded-xl bg-[#1246c8]/25" />
    </div>
  );
}

export default function LoginPage() {
  return (
    <AuthShell
      mode="login"
      title="Sign in"
      subtitle="Use your email and password to continue."
    >
      <Suspense fallback={<LoginFormSkeleton />}>
        <LoginForm />
      </Suspense>
    </AuthShell>
  );
}
