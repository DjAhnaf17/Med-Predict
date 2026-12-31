"use client";
import { useRef, useEffect, useSyncExternalStore, type ReactNode } from "react";
import { Moon, Sun, X } from "lucide-react";

function subscribe(update: () => void) {
  window.addEventListener("med-theme", update);
  window.addEventListener("storage", update);
  return () => {
    window.removeEventListener("med-theme", update);
    window.removeEventListener("storage", update);
  };
}
let fallback = false;
function readTheme() {
  try {
    return localStorage.getItem("med-theme") === "night";
  } catch {
    return fallback;
  }
}
export function ThemeButton() {
  const night = useSyncExternalStore(subscribe, readTheme, () => false);
  useEffect(() => {
    document.documentElement.classList.toggle("night", night);
    return () => document.documentElement.classList.remove("night");
  }, [night]);
  return (
    <button
      className="icon-action"
      aria-label={night ? "Use light theme" : "Use dark theme"}
      onClick={() => {
        fallback = !night;
        try {
          localStorage.setItem("med-theme", night ? "day" : "night");
        } catch {}
        window.dispatchEvent(new Event("med-theme"));
      }}
    >
      {night ? <Sun size={19} /> : <Moon size={19} />}
    </button>
  );
}
export function MobileDrawer({
  children,
  close,
}: {
  children: ReactNode;
  close: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      dialog.close();
      document.body.style.overflow = previous;
    };
  }, []);
  return (
    <dialog
      aria-label="Navigation"
      className="portal-drawer"
      ref={ref}
      onCancel={(event) => {
        if (event.target === event.currentTarget) close();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) close();
      }}
    >
      <div className="relative h-full overflow-auto">
        <button
          aria-label="Close menu"
          className="icon-action absolute right-2 top-3"
          onClick={close}
        >
          <X size={18} />
        </button>
        {children}
      </div>
    </dialog>
  );
}
