import { Suspense } from "react";
import { AuthShell } from "@/components/AuthShell";
import { RegisterForm } from "@/components/RegisterForm";

export const metadata = { title: "Doctor registration" };

export default function RegisterFormPage() {
  return (
    <AuthShell doctor>
      <Suspense fallback={<p role="status">Loading…</p>}>
        <RegisterForm doctor />
      </Suspense>
    </AuthShell>
  );
}
