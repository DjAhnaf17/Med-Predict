"use client";

import { useEffect, useRef } from "react";
import Link from "next/link";
import { animate } from "animejs";

interface BrandLogoProps {
  href?: string;
  size?: "sm" | "md" | "lg";
}

export function BrandLogo({ href = "/login", size = "md" }: BrandLogoProps) {
  const pulseRef = useRef<SVGPathElement | null>(null);

  useEffect(() => {
    const path = pulseRef.current;
    if (!path) return;
    const prefersReduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;
    if (prefersReduced) return;

    const length = path.getTotalLength();
    path.style.strokeDasharray = `${length}`;
    path.style.strokeDashoffset = `${length}`;

    const anim = animate(path, {
      strokeDashoffset: [length, 0],
      duration: 950,
      ease: "outCubic",
    });

    return () => {
      anim.pause();
    };
  }, []);

  const iconBox =
    size === "sm"
      ? "h-9 w-9 rounded-xl"
      : size === "lg"
        ? "h-11 w-11 rounded-2xl"
        : "h-10 w-10 rounded-xl";
  const svgSize = size === "sm" ? 20 : size === "lg" ? 24 : 22;
  const wordSize =
    size === "sm" ? "text-lg" : size === "lg" ? "text-2xl" : "text-xl";

  const content = (
    <span className="inline-flex items-center gap-2.5 select-none">
      <span
        className={`${iconBox} flex shrink-0 items-center justify-center bg-[#1246c8] shadow-md shadow-[#1246c8]/25`}
        aria-hidden="true"
      >
        <svg
          width={svgSize}
          height={svgSize}
          viewBox="0 0 32 32"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
        >
          <path
            d="M13 5C13 3.89543 13.8954 3 15 3H17C18.1046 3 19 3.89543 19 5V13H27C28.1046 13 29 13.8954 29 15V17C29 18.1046 28.1046 19 27 19H19V27C19 28.1046 18.1046 29 17 29H15C13.8954 29 13 28.1046 13 27V19H5C3.89543 19 3 18.1046 3 17V15C3 13.8954 3.89543 13 5 13H13V5Z"
            fill="rgba(255,255,255,0.22)"
            stroke="#FFFFFF"
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
          <path
            ref={pulseRef}
            d="M6.5 16H11.5L13.8 11.5L16.5 20.5L18.8 14L20.6 16H25.5"
            stroke="#FFFFFF"
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </span>
      <span className={`${wordSize} font-bold tracking-tight text-[#0f2544]`}>
        Med-<span className="text-[#1246c8]">Predict</span>
      </span>
    </span>
  );

  if (!href) return content;

  return (
    <Link
      href={href}
      className="inline-flex w-fit rounded-xl focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 focus-visible:ring-offset-2"
      aria-label="Med-Predict home"
    >
      {content}
    </Link>
  );
}
