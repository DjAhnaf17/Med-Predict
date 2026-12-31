"use client";

import { useRef, type ReactNode } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { useGSAP } from "@gsap/react";

gsap.registerPlugin(useGSAP, ScrollTrigger);

interface MotionRevealProps {
  children: ReactNode;
  className?: string;
  staggerSelector?: string;
  y?: number;
  duration?: number;
  delay?: number;
  scroll?: boolean;
}

export function MotionReveal({
  children,
  className,
  staggerSelector,
  y = 6,
  duration = 0.24,
  delay = 0,
  scroll = false,
}: MotionRevealProps) {
  const ref = useRef<HTMLDivElement | null>(null);

  useGSAP(
    () => {
      const container = ref.current;
      if (!container) return;

      const prefersReduced = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
      ).matches;
      if (prefersReduced) return;

      const targets = staggerSelector
        ? container.querySelectorAll(staggerSelector)
        : container;

      gsap.from(targets, {
        y,
        opacity: 0,
        duration: Math.min(duration, 0.28),
        delay,
        stagger: staggerSelector ? 0.025 : 0,
        ease: "power3.out",
        clearProps: "transform,opacity",
        ...(scroll
          ? {
              scrollTrigger: {
                trigger: container,
                start: "top 90%",
                once: true,
              },
            }
          : {}),
      });
    },
    { scope: ref }
  );

  return (
    <div ref={ref} className={className}>
      {children}
    </div>
  );
}
