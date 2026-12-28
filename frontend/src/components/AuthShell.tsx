"use client";

import Image from "next/image";
import Link from "next/link";

interface AuthShellProps {
  mode: "login" | "register" | "doctor";
  title: string;
  subtitle: string;
  children: React.ReactNode;
}

const AUTH_MEDIA: Record<
  AuthShellProps["mode"],
  { src: string; alt: string; label: string; caption: string; position: string }
> = {
  login: {
    src: "/images/auth-patient-login.jpg",
    alt: "Patient reviewing health updates on a laptop at home in morning light",
    label: "Patient portal",
    caption: "Your symptom history and visit summaries, ready when you need them.",
    position: "object-center",
  },
  register: {
    src: "/images/auth-patient-register.jpg",
    alt: "Doctor listening attentively to a smiling patient inside a sunlit clinic",
    label: "Get started",
    caption: "Start tracking symptoms and visit notes in under a minute.",
    position: "object-center",
  },
  doctor: {
    src: "/images/auth-doctor-login.jpg",
    alt: "Physician in a white coat reviewing patient records on a tablet in a modern hospital corridor",
    label: "Clinician portal",
    caption: "Scheduled visits, private notes, and verifiable prescription PDFs.",
    position: "object-top",
  },
};

export function AuthShell({ mode, title, subtitle, children }: AuthShellProps) {
  const media = AUTH_MEDIA[mode];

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
              className="h-8 w-8 rounded-lg object-cover"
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

      <main className="mx-auto grid min-h-[calc(100vh-4rem)] max-w-5xl grid-cols-1 items-center gap-8 px-4 py-8 sm:px-6 lg:grid-cols-[1.02fr_440px] lg:gap-12 lg:py-12">
        {/* Left editorial photograph panel (desktop) */}
        <aside className="relative hidden overflow-hidden rounded-2xl border border-slate-200 bg-slate-100 shadow-xs lg:block lg:aspect-[4/5] lg:max-h-[640px] lg:w-full">
          <Image
            src={media.src}
            alt={media.alt}
            fill
            priority
            sizes="(min-width: 1024px) 520px, 0px"
            className={`object-cover ${media.position}`}
          />
          <div
            aria-hidden="true"
            className="absolute inset-0 bg-gradient-to-t from-[#0f2544]/80 via-[#0f2544]/15 to-transparent"
          />
          <div className="absolute inset-x-0 bottom-0 p-7 text-white">
            <p className="text-[11px] font-medium tracking-[0.12em] text-white/80 uppercase">
              {media.label}
            </p>
            <p className="mt-1.5 max-w-sm text-lg leading-snug font-medium text-white">
              {media.caption}
            </p>
          </div>
        </aside>

        {/* Right form card */}
        <section className="mx-auto w-full max-w-[440px] rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-8">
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
            <h1 className="text-xl font-semibold tracking-tight text-[#0f2544]">
              {title}
            </h1>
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
