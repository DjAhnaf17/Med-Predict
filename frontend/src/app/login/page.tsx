import { Suspense } from "react";
import { AuthShell } from "@/components/AuthShell";
import { LoginForm } from "@/components/LoginForm";

export const metadata = { title: "Patient sign in" };

export default function LoginFormPage() {
  return (
    <AuthShell>
      <Suspense fallback={<p role="status">Loading…</p>}>
        <LoginForm />
      </Suspense>
    </AuthShell>
  );
}
