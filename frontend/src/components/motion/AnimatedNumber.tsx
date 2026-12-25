"use client";

import { useEffect, useRef } from "react";
import { animate } from "animejs";

interface AnimatedNumberProps {
  value: number;
  pad?: number;
  suffix?: string;
  duration?: number;
  className?: string;
}

export function AnimatedNumber({
  value,
  pad = 0,
  suffix = "",
  duration = 700,
  className,
}: AnimatedNumberProps) {
  const spanRef = useRef<HTMLSpanElement | null>(null);
  const currentRef = useRef<number>(0);

  useEffect(() => {
    const el = spanRef.current;
    if (!el) return;

    const format = (num: number) => {
      const rounded = Math.round(num);
      const str = pad > 0 ? String(rounded).padStart(pad, "0") : String(rounded);
      return `${str}${suffix}`;
    };

    const prefersReduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;

    if (prefersReduced) {
      currentRef.current = value;
      el.textContent = format(value);
      return;
    }

    const proxy = { n: currentRef.current };
    const anim = animate(proxy, {
      n: value,
      duration,
      ease: "outExpo",
      onUpdate: () => {
        el.textContent = format(proxy.n);
      },
      onComplete: () => {
        currentRef.current = value;
        el.textContent = format(value);
      },
    });

    return () => {
      anim.pause();
    };
  }, [value, pad, suffix, duration]);

  const initialText =
    pad > 0 ? String(Math.round(value)).padStart(pad, "0") : String(Math.round(value));

  return (
    <span ref={spanRef} className={className}>
      {initialText}
      {suffix}
    </span>
  );
}
