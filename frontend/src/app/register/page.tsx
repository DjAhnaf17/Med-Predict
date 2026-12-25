import type { Metadata } from "next";
import { AuthShell } from "@/components/AuthShell";
import { RegisterForm } from "@/components/RegisterForm";

export const metadata: Metadata = {
  title: "Create Account",
  description: "Register your private Med-Predict patient account with email and password.",
};

export default function RegisterPage() {
  return (
    <AuthShell
      mode="register"
      title="Create account"
      subtitle="Sign up with your email and password."
    >
      <RegisterForm />
    </AuthShell>
  );
}
