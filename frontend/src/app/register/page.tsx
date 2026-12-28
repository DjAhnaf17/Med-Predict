import { Suspense } from "react";
import { AuthShell } from "@/components/AuthShell";
import { RegisterForm } from "@/components/RegisterForm";

export const metadata = { title: "Patient registration" };

export default function RegisterFormPage() {
  return (
    <AuthShell>
      <Suspense fallback={<p role="status">Loading…</p>}>
        <RegisterForm />
      </Suspense>
    </AuthShell>
  );
}
