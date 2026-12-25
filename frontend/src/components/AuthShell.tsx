"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import {
  CalendarCheck2,
  ClipboardList,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { BrandLogo } from "./BrandLogo";
import { MotionReveal } from "./motion/MotionReveal";

const ClinicalBackdrop3D = dynamic(
  () =>
    import("./motion/ClinicalBackdrop3D").then((m) => m.ClinicalBackdrop3D),
  { ssr: false }
);

interface AuthShellProps {
  mode: "login" | "register" | "doctor";
  title: string;
  subtitle: string;
  children: React.ReactNode;
}

export function AuthShell({ mode, title, subtitle, children }: AuthShellProps) {
  return (
    <div className="med-page-bg relative flex min-h-screen w-full items-center justify-center overflow-x-clip px-4 py-8 sm:px-6 lg:py-12">
      {/* Subtle interactive Three.js molecular backdrop */}
      <ClinicalBackdrop3D />

      {/* Main elevated white container */}
      <MotionReveal
        y={18}
        duration={0.6}
        className="relative z-10 w-full max-w-5xl"
      >
        <main className="med-shell grid w-full grid-cols-1 overflow-hidden rounded-[28px] lg:grid-cols-[1.06fr_0.94fr]">
          {/* Left: Soft blue-tinted summary panel (desktop) */}
          <section
            aria-label="About Med-Predict"
            className="hidden flex-col justify-between bg-[#f3f6fd] p-10 lg:flex xl:p-12"
          >
            <div>
              <BrandLogo size="lg" />

              <h1 className="mt-10 max-w-sm text-[2rem] leading-[1.2] font-bold tracking-tight text-[#0f2544]">
                Check symptoms and get clear next steps.
              </h1>
              <p className="mt-3 max-w-sm text-[15px] leading-relaxed text-[#5a6b84]">
                Sign in to view your dashboard, update your health profile, and
                review past symptom checks.
              </p>

              {/* Staggered GSAP preview cards */}
              <MotionReveal
                staggerSelector=".auth-feat-card"
                y={12}
                delay={0.12}
                className="mt-9 space-y-3.5"
              >
                <div className="auth-feat-card med-hover-lift flex items-center gap-4 rounded-2xl bg-white p-4 shadow-[0_6px_20px_-10px_rgba(18,52,130,0.14)] ring-1 ring-[#e4ecfb]">
                  <div className="med-icon-ring flex h-12 w-12 shrink-0 items-center justify-center rounded-full">
                    <Stethoscope className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-[#0f2544]">
                      Symptom checks
                    </p>
                    <p className="text-xs text-[#5a6b84]">
                      Answer a few quick questions about how you feel.
                    </p>
                  </div>
                </div>

                <div className="auth-feat-card med-hover-lift flex items-center gap-4 rounded-2xl bg-white p-4 shadow-[0_6px_20px_-10px_rgba(18,52,130,0.14)] ring-1 ring-[#e4ecfb]">
                  <div className="med-icon-ring flex h-12 w-12 shrink-0 items-center justify-center rounded-full">
                    <ClipboardList className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-[#0f2544]">
                      Health profile
                    </p>
                    <p className="text-xs text-[#5a6b84]">
                      Keep your allergies and past conditions in one place.
                    </p>
                  </div>
                </div>

                <div className="auth-feat-card med-hover-lift flex items-center gap-4 rounded-2xl bg-white p-4 shadow-[0_6px_20px_-10px_rgba(18,52,130,0.14)] ring-1 ring-[#e4ecfb]">
                  <div className="med-icon-ring flex h-12 w-12 shrink-0 items-center justify-center rounded-full">
                    <CalendarCheck2 className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-[#0f2544]">
                      Past records
                    </p>
                    <p className="text-xs text-[#5a6b84]">
                      Look back at previous checks before visiting a doctor.
                    </p>
                  </div>
                </div>
              </MotionReveal>
            </div>

            <div className="mt-10 flex items-center gap-2 text-xs font-medium text-[#5a6b84]">
              <ShieldCheck
                className="h-4 w-4 shrink-0 text-[#1246c8]"
                aria-hidden="true"
              />
              <span>Email and password login only.</span>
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
              {mode !== "doctor" && (
                <nav
                  aria-label="Authentication mode"
                  className="mb-7 grid grid-cols-2 rounded-xl bg-[#eff4ff] p-1 ring-1 ring-[#e2ebfc]"
                >
                  <Link
                    href="/login"
                    aria-current={mode === "login" ? "page" : undefined}
                    className={`flex h-10 items-center justify-center rounded-lg text-sm font-semibold transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 ${
                      mode === "login"
                        ? "bg-[#1246c8] text-white shadow-sm"
                        : "text-[#5a6b84] hover:text-[#0f2544]"
                    }`}
                  >
                    Sign In
                  </Link>
                  <Link
                    href="/register"
                    aria-current={mode === "register" ? "page" : undefined}
                    className={`flex h-10 items-center justify-center rounded-lg text-sm font-semibold transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 ${
                      mode === "register"
                        ? "bg-[#1246c8] text-white shadow-sm"
                        : "text-[#5a6b84] hover:text-[#0f2544]"
                    }`}
                  >
                    Sign Up
                  </Link>
                </nav>
              )}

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
      </MotionReveal>
    </div>
  );
}
