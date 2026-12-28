import { Suspense } from "react";
import { AuthShell } from "@/components/AuthShell";
import { LoginForm } from "@/components/LoginForm";

export const metadata = { title: "Doctor sign in" };

export default function LoginFormPage() {
  return (
    <AuthShell doctor>
      <Suspense fallback={<p role="status">Loading…</p>}>
        <LoginForm doctor />
      </Suspense>
    </AuthShell>
  );
}
