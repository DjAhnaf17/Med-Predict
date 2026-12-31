"use client";

import { HeartPulse } from "lucide-react";
import Link from "next/link";

interface BrandLogoProps {
  href?: string;
  size?: "sm" | "md" | "lg";
}

export function BrandLogo({ href = "/", size = "md" }: BrandLogoProps) {
  const px = size === "sm" ? 32 : size === "lg" ? 40 : 36;
  const radius =
    size === "sm" ? "rounded-lg" : size === "lg" ? "rounded-xl" : "rounded-lg";
  const wordSize =
    size === "sm" ? "text-base" : size === "lg" ? "text-xl" : "text-lg";

  const content = (
    <span className="brand-word inline-flex items-center gap-2.5 select-none">
      <span className={radius+" brand-mark"} style={{width:px,height:px}}>
        <HeartPulse size={px*.72} strokeWidth={2.2} aria-hidden="true"/>
      </span>
      <span className={`${wordSize} font-bold tracking-tight text-[#0f2544]`}>
        Med-Predict
      </span>
    </span>
  );

  if (!href) return content;

  return (
    <Link
      href={href}
      aria-label="Med-Predict home"
      className="inline-flex items-center focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/50 focus-visible:ring-offset-2 rounded-lg"
    >
      {content}
    </Link>
  );
}
