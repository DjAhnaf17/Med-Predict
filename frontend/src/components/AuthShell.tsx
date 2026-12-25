import Link from "next/link";
import {
  CalendarCheck2,
  ClipboardList,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { BrandLogo } from "./BrandLogo";

interface AuthShellProps {
  mode: "login" | "register" | "doctor";
  title: string;
  subtitle: string;
  children: React.ReactNode;
}

export function AuthShell({ mode, title, subtitle, children }: AuthShellProps) {
  const doctor = mode === "doctor";
  return (
    <div className="med-page-bg relative flex min-h-screen w-full items-center justify-center overflow-x-hidden px-4 py-8 sm:px-6 lg:py-12">
      {/* Subtle geometric arcs echoing the reference backdrop */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 overflow-hidden"
      >
        <div className="absolute -top-40 left-1/2 h-[34rem] w-[34rem] -translate-x-1/2 rounded-full border-2 border-dashed border-[#1246c8]/15" />
        <div className="absolute -bottom-28 -left-20 h-80 w-80 rounded-full bg-[#1246c8]/[0.06]" />
        <div className="absolute -right-24 -bottom-16 h-96 w-96 rounded-full bg-white/40" />
      </div>

      {/* Main elevated white container */}
      <main className="med-shell animate-fade-up relative z-10 grid w-full max-w-5xl grid-cols-1 overflow-hidden rounded-[28px] lg:grid-cols-[1.06fr_0.94fr]">
        {/* Left: Soft blue-tinted summary panel (desktop) */}
        <section
          aria-label="About Med-Predict"
          className="hidden flex-col justify-between bg-[#f3f6fd] p-10 lg:flex xl:p-12"
        >
          <div>
            <BrandLogo size="lg" />

            <h1 className="mt-10 max-w-sm text-[2rem] leading-[1.2] font-bold tracking-tight text-[#0f2544]">
              {doctor ? "Review patient requests in one place." : "Check symptoms and get clear next steps."}
            </h1>
            <p className="mt-3 max-w-sm text-[15px] leading-relaxed text-[#5a6b84]">
              {doctor ? "Sign in to manage appointments, review shared reports and respond to patients." : "Sign in to view your dashboard, update your health profile, and review past symptom checks."}
            </p>

            {/* Clean mini dashboard preview cards matching the reference aesthetic */}
            <div className="mt-9 space-y-3.5">
              <div className="flex items-center gap-4 rounded-2xl bg-white p-4 shadow-[0_6px_20px_-10px_rgba(18,52,130,0.14)] ring-1 ring-[#e4ecfb]">
                <div className="med-icon-ring flex h-12 w-12 shrink-0 items-center justify-center rounded-full">
                  <Stethoscope className="h-5 w-5" aria-hidden="true" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-[#0f2544]">
                    {doctor ? "Appointments" : "Symptom checks"}
                  </p>
                  <p className="text-xs text-[#5a6b84]">
                    {doctor ? "Accept or decline individual patient requests." : "Answer a few quick questions about how you feel."}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-4 rounded-2xl bg-white p-4 shadow-[0_6px_20px_-10px_rgba(18,52,130,0.14)] ring-1 ring-[#e4ecfb]">
                <div className="med-icon-ring flex h-12 w-12 shrink-0 items-center justify-center rounded-full">
                  <ClipboardList className="h-5 w-5" aria-hidden="true" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-[#0f2544]">
                    {doctor ? "Patient reports" : "Health profile"}
                  </p>
                  <p className="text-xs text-[#5a6b84]">
                    {doctor ? "Read the reports patients share with you." : "Keep your allergies and past conditions in one place."}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-4 rounded-2xl bg-white p-4 shadow-[0_6px_20px_-10px_rgba(18,52,130,0.14)] ring-1 ring-[#e4ecfb]">
                <div className="med-icon-ring flex h-12 w-12 shrink-0 items-center justify-center rounded-full">
                  <CalendarCheck2 className="h-5 w-5" aria-hidden="true" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-[#0f2544]">
                    {doctor ? "Recommendations" : "Past records"}
                  </p>
                  <p className="text-xs text-[#5a6b84]">
                    {doctor ? "Send a follow-up directly to your patient." : "Look back at previous checks before visiting a doctor."}
                  </p>
                </div>
              </div>
            </div>
          </div>

          <div className="mt-10 flex items-center gap-2 text-xs font-medium text-[#5a6b84]">
            <ShieldCheck
              className="h-4 w-4 shrink-0 text-[#1246c8]"
              aria-hidden="true"
            />
            <span>Sign in with your password and email code.</span>
          </div>
        </section>

        {/* Right: Clean white authentication form panel */}
        <section className="flex flex-col justify-center bg-white p-6 sm:p-10 lg:p-11">
          <div className="mx-auto w-full max-w-[400px]">
            {/* Mobile Logo */}
            <div className="mb-7 flex justify-center lg:hidden">
              <BrandLogo size="md" />
            </div>

            {/* Segmented Mode Switcher */}
            <nav
              aria-label="Authentication mode"
              className="mb-7 grid grid-cols-2 rounded-xl bg-[#eff4ff] p-1 ring-1 ring-[#e2ebfc]"
            >
              <Link
                href="/login"
                aria-current={mode === "login" ? "page" : undefined}
                className={`flex h-10 items-center justify-center rounded-lg text-sm font-semibold transition-all duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 ${
                  mode === "login"
                    ? "bg-[#1246c8] text-white shadow-sm"
                    : "text-[#5a6b84] hover:text-[#0f2544]"
                }`}
              >
                {doctor ? "Patient" : "Sign In"}
              </Link>
              <Link
                href={doctor ? "/doctor/login" : "/register"}
                aria-current={mode !== "login" ? "page" : undefined}
                className={`flex h-10 items-center justify-center rounded-lg text-sm font-semibold transition-all duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 ${
                  mode !== "login"
                    ? "bg-[#1246c8] text-white shadow-sm"
                    : "text-[#5a6b84] hover:text-[#0f2544]"
                }`}
              >
                {doctor ? "Doctor" : "Sign Up"}
              </Link>
            </nav>

            <header className="mb-6">
              <h2 className="text-2xl font-bold tracking-tight text-[#0f2544]">
                {title}
              </h2>
              <p className="mt-1.5 text-sm text-[#5a6b84]">{subtitle}</p>
            </header>

            {children}

            <p className="mt-7 text-center text-[11px] leading-relaxed text-[#7a8ba3]">
              For informational use only. Always consult a doctor for medical
              advice.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
