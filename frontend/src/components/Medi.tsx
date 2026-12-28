"use client";

import { useRef, useState, type RefObject, type ReactNode } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowUpRight,
  CalendarDays,
  Maximize2,
  MessageCircle,
  Minimize2,
  Minus,
  Pill,
  Salad,
  ScanLine,
  Stethoscope,
  X,
} from "lucide-react";

const tools = [
  ["ai-chat", "Talk to AI", MessageCircle],
  ["symptom-check", "Check my symptoms", Stethoscope],
  ["diet", "Plan my meals", Salad],
  ["lab-scanner", "Explain my report", ScanLine],
  ["appointments", "Book a doctor", CalendarDays],
  ["prescriptions", "View my medications", Pill],
] as const;

type Tool = (typeof tools)[number][0];

export function Medi({
  panel,
  name,
  navigate,
  inline,
  children,
}: {
  panel: RefObject<HTMLDialogElement | null>;
  name: string;
  navigate: (key: Tool) => void;
  inline: boolean;
  children: ReactNode;
}) {
  const touch = useRef<number | null>(null);
  const [chat, setChat] = useState(false);
  const [wide, setWide] = useState(false);
  const [started, start] = useState(false);
  const [open, setOpen] = useState(false);
  function dismiss() {
    panel.current?.close();
  }
  function choose(tool: Tool) {
    if (tool === "ai-chat" && !inline) {
      start(true);
      setChat(true);
      requestAnimationFrame(() =>
        panel.current
          ?.querySelector<HTMLTextAreaElement>(".composer textarea")
          ?.focus({ preventScroll: true }),
      );
      return;
    }
    navigate(tool);
    requestAnimationFrame(() =>
      document
        .querySelector<HTMLElement>("main h1")
        ?.focus({ preventScroll: true }),
    );
  }
  return (
    <>
      <button
        type="button"
        className="medi-launch no-print"
        aria-label="Open Medi, your health companion"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => {
          panel.current?.showModal();
          setOpen(true);
        }}
      >
        <span className="medi-orb">
          <Activity size={26} />
        </span>
        <strong>Medi</strong>
      </button>
      <dialog
        ref={panel}
        className={"medi-panel" + (wide ? " medi-wide" : "")}
        aria-label="Medi health companion"
        onClose={() => {
          setOpen(false);
          setWide(false);
        }}
        onClick={(e) => {
          if (e.target === panel.current) {
            const box = e.currentTarget.getBoundingClientRect();
            if (
              e.clientX < box.left ||
              e.clientX > box.right ||
              e.clientY < box.top ||
              e.clientY > box.bottom
            )
              dismiss();
          }
        }}
      >
        <header
          onTouchStart={(e) => {
            touch.current = e.touches[0].clientY;
          }}
          onTouchEnd={(e) => {
            if (
              touch.current !== null &&
              e.changedTouches[0].clientY - touch.current > 80
            )
              dismiss();
            touch.current = null;
          }}
        >
          {chat ? (
            <button
              aria-label="Back to Medi actions"
              onClick={() => {
                setChat(false);
                requestAnimationFrame(() =>
                  panel.current
                    ?.querySelector<HTMLButtonElement>(".medi-tools button")
                    ?.focus(),
                );
              }}
            >
              <ArrowLeft size={19} />
            </button>
          ) : (
            <span className="medi-orb">
              <Activity size={21} />
            </span>
          )}
          <div>
            <strong>Medi</strong>
            <small>Health companion</small>
          </div>
          <button
            aria-label={wide ? "Restore panel" : "Expand panel"}
            onClick={() => setWide(!wide)}
          >
            {wide ? <Minimize2 size={18} /> : <Maximize2 size={18} />}
          </button>
          <button aria-label="Minimize Medi" onClick={dismiss}>
            <Minus size={20} />
          </button>
          <button
            aria-label="Close Medi and clear panel chat"
            onClick={() => {
              dismiss();
              start(false);
              setChat(false);
            }}
          >
            <X size={20} />
          </button>
        </header>
        {!chat && (
          <div className="medi-home">
            <h2>Hello{name ? ", " + name : ""}</h2>
            <p>What would you like to do today?</p>
            <div className="medi-tools">
              {tools.map(([key, label, Icon]) => (
                <button key={key} onClick={() => choose(key)}>
                  <span>
                    <Icon size={21} />
                  </span>
                  <ArrowUpRight size={16} />
                  <strong>
                    {key === "ai-chat" && started ? "Resume chat" : label}
                  </strong>
                </button>
              ))}
            </div>
            <small>
              For information only. For emergencies, contact local emergency
              services.
            </small>
          </div>
        )}
        {started && (
          <div hidden={!chat} className="medi-chat">
            {children}
          </div>
        )}
      </dialog>
    </>
  );
}
