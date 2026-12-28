"use client";

import { useLayoutEffect, useState } from "react";
import { Activity, ArrowLeft, ShieldCheck } from "lucide-react";
import Link from "next/link";
import { BrandLogo } from "./BrandLogo";
import { HeartArt } from "./HeartArt";
import { ThemeButton } from "./PortalControls";

interface AuthShellProps {
  doctor?: boolean;
  title?: string;
  subtitle?: string;
  children: React.ReactNode;
}

export function AuthShell({
  doctor = false,
  title,
  subtitle,
  children,
}: AuthShellProps) {
  // Cache Components keeps hidden routes mounted. Discard credentials and OTP
  // state when the user leaves this screen, including on back navigation.
  const [visit, setVisit] = useState(0);
  useLayoutEffect(() => () => setVisit((previous) => previous + 1), []);
  return (
    <div className="auth-page">
      <header>
        <div>
          <BrandLogo size="lg" />
          <Link href="/" className="auth-home">
            <ArrowLeft size={16} />
            Home
          </Link>
          <ThemeButton />
        </div>
      </header>
      <main>
        <div className="auth-hero" aria-hidden="true">
          <p className="eyebrow">
            <Activity size={19} />
            {doctor ? "Doctor workspace" : "Personal health assistant"}
          </p>
          <p className="auth-headline">
            {doctor ? "Your practice." : "Your health."}
            <br />
            <span>{doctor ? "In one place." : "Understood better."}</span>
          </p>
          <HeartArt doctor={doctor} />
        </div>
        <div className="auth-panel">
          <section key={visit} className="auth-card">
            {title && (
              <div className="auth-support">
                <h1>{title}</h1>
                <p>{subtitle}</p>
                {children}
              </div>
            )}
            {!title && children}
          </section>
          <small>
            <ShieldCheck size={16} />
            Email verification · Research demo
          </small>
        </div>
      </main>
    </div>
  );
}
