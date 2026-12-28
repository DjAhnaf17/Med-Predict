"use client";

import Image from "next/image";
import Link from "next/link";

interface AuthShellProps {
  mode: "login" | "register" | "doctor";
  title: string;
  subtitle: string;
  children: React.ReactNode;
}

export function AuthShell({ mode, title, subtitle, children }: AuthShellProps) {
  return (
    <div className="min-h-screen w-full bg-[#f8fafc] text-slate-900">
      {/* Simple top bar */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-16 max-w-5xl items-center justify-between px-4 sm:px-6">
          <Link
            href="/"
            className="inline-flex items-center gap-2.5 text-base font-bold tracking-tight text-[#0f2544]"
          >
            <Image
              src="/med-predict-logo.jpg"
              alt="Med-Predict"
              width={32}
              height={32}
              className="h-8 w-8 rounded-lg border border-slate-200 object-cover"
            />
            <span>Med-Predict</span>
          </Link>
          <div className="flex items-center gap-4 text-xs font-medium text-slate-600">
            {mode !== "doctor" ? (
              <Link
                href="/doctor/login"
                className="transition hover:text-[#1246c8]"
              >
                Doctor sign in
              </Link>
            ) : (
              <Link href="/login" className="transition hover:text-[#1246c8]">
                Patient sign in
              </Link>
            )}
            <Link href="/" className="transition hover:text-[#1246c8]">
              Home
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto grid min-h-[calc(100vh-4rem)] max-w-5xl grid-cols-1 items-center gap-10 px-4 py-10 sm:px-6 lg:grid-cols-[1fr_440px] lg:gap-16 lg:py-16">
        {/* Left editorial column (desktop) */}
        <aside className="hidden space-y-6 lg:block">
          <h1 className="max-w-md text-[2.25rem] leading-[1.15] font-semibold tracking-tight text-[#0f2544]">
            {mode === "doctor"
              ? "Clinician workspace for scheduled visits."
              : mode === "register"
                ? "Create your account in under a minute."
                : "Your symptom history and visits, in one place."}
          </h1>
          <p className="max-w-md text-[15px] leading-relaxed text-slate-600">
            {mode === "doctor"
              ? "Review shared reports, manage consultation slots, write private visit notes, and issue verifiable prescription PDFs."
              : "Check symptoms before an appointment, keep allergies and conditions up to date, and download clean PDF summaries for your doctor."}
          </p>

          <dl className="max-w-md divide-y divide-slate-200 border-t border-b border-slate-200 text-sm">
            <div className="py-3.5">
              <dt className="font-medium text-slate-900">
                Email verification required
              </dt>
              <dd className="mt-0.5 text-slate-600">
                New accounts are activated from the link sent to your inbox.
              </dd>
            </div>
            <div className="py-3.5">
              <dt className="font-medium text-slate-900">
                Password + one-time sign-in code
              </dt>
              <dd className="mt-0.5 text-slate-600">
                No social logins. Every session is protected with a single-use
                email code.
              </dd>
            </div>
            <div className="py-3.5">
              <dt className="font-medium text-slate-900">
                Printable reports &amp; records
              </dt>
              <dd className="mt-0.5 text-slate-600">
                Download or email symptom summaries and signed prescription
                PDFs.
              </dd>
            </div>
          </dl>
        </aside>

        {/* Right form card */}
        <section className="mx-auto w-full max-w-[440px] rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
          {mode !== "doctor" && (
            <nav
              aria-label="Authentication mode"
              className="mb-6 grid grid-cols-2 border-b border-slate-200"
            >
              <Link
                href="/login"
                aria-current={mode === "login" ? "page" : undefined}
                className={`-mb-px border-b-2 pb-3 text-center text-sm font-medium transition ${
                  mode === "login"
                    ? "border-[#1246c8] text-[#0f2544]"
                    : "border-transparent text-slate-500 hover:text-slate-800"
                }`}
              >
                Sign in
              </Link>
              <Link
                href="/register"
                aria-current={mode === "register" ? "page" : undefined}
                className={`-mb-px border-b-2 pb-3 text-center text-sm font-medium transition ${
                  mode === "register"
                    ? "border-[#1246c8] text-[#0f2544]"
                    : "border-transparent text-slate-500 hover:text-slate-800"
                }`}
              >
                Create account
              </Link>
            </nav>
          )}

          <header className="mb-6">
            <h2 className="text-xl font-semibold tracking-tight text-[#0f2544]">
              {title}
            </h2>
            <p className="mt-1 text-sm text-slate-600">{subtitle}</p>
          </header>

          {children}

          <p className="mt-6 border-t border-slate-100 pt-4 text-center text-[11px] leading-relaxed text-slate-500">
            For informational use only. Always consult a licensed doctor for
            medical advice.
          </p>
        </section>
      </main>
    </div>
  );
}
