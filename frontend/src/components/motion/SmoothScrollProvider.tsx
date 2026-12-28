"use client";
import { useEffect, type ReactNode } from "react";


export function SmoothScrollProvider({ children }: { children: ReactNode }) {

  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches)
      return;
    let closed = false;
    let dispose: () => void;
    import("lenis").then(({ default: Lenis }) => {
      if (closed) return;
      const scroll = new Lenis({
        autoRaf: true,
        duration: 0.8,
        anchors: true,
        prevent: (el) => !!el.closest("[data-lenis-prevent]"),
      });
      dispose = () => scroll.destroy();
    });
    return () => {
      closed = true;
      dispose?.();
    };
  }, []);
  return children;
}
