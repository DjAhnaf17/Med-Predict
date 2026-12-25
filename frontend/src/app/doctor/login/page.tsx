import { Suspense } from "react";
import { AuthShell } from "@/components/AuthShell";
import { LoginForm } from "@/components/LoginForm";

export const metadata = { title: "Doctor sign in" };

export default function DoctorLogin() {
  return (
    <AuthShell mode="doctor" title="Doctor sign in" subtitle="Use your approved account to continue.">
      <Suspense fallback={<p>Loading…</p>}><LoginForm doctor /></Suspense>
    </AuthShell>
  );
}
