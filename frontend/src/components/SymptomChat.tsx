import { SamVoice, type SamVoiceHandle } from "./SamVoice";
import type { Language } from "@/lib/sam";
import type { Assistant } from "@/lib/assistant";
import { useEffect, useRef, type RefObject } from "react";
import {
  AudioLines,
  ArrowUp,
  Activity,
  RotateCcw,
  Leaf,
  CalendarDays,
} from "lucide-react";

export type ChatEntry = {
  speaker: "You" | "Assistant";
  text: string;
  language?: Language;
  original?: string;
};

interface Props {
  language: Language;
  changeLanguage: (value: Language) => void;
  active: Assistant;
  choose?: (tool: Assistant) => void;
  children: React.ReactNode;
  entries: ChatEntry[];
  draft: string;
  pending: string | null;
  busy: boolean;
  progress: string;
  onDraft: (text: string) => void;
  onSend: (text: string) => void;
  voiceRef?: RefObject<SamVoiceHandle | null>;
  reset: () => void;
}

export function SymptomChat({
  children,
  language,
  changeLanguage,
  active,
  choose,
  entries,
  draft,
  pending,
  busy,
  progress,
  onDraft,
  onSend,
  voiceRef,
  reset,
}: Props) {
  const voice = useRef<HTMLDivElement>(null);
  const log = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
    if (entries.length && !busy) input.current?.focus({ preventScroll: true });
  }, [entries, busy]);

  const replies =
    pending === "fever"
      ? ["Mild", "High", "Skip"]
      : pending
        ? ["Yes", "No"]
        : [];
  return (
    <>
      <div className="flex items-center justify-between pb-4">
        <h2 className="font-semibold text-[#0f2544]">
          {choose ? "Chat with Sam" : "Symptom chat"}
        </h2>
        {choose && (
          <button
            type="button"
            aria-label="Voice controls"
            className="icon-action"
            onClick={() => {
              voice.current?.scrollIntoView({ block: "center" });
              voice.current
                ?.querySelector("select")
                ?.focus({ preventScroll: true });
            }}
          >
            <AudioLines size={20} />
          </button>
        )}
        <button
          type="button"
          onClick={reset}
          className="flex items-center gap-1.5 text-sm text-slate-600 hover:text-blue-700"
        >
          <RotateCcw size={14} /> Start over
        </button>
      </div>
      {choose && (
        <div
          className="flex flex-wrap gap-2"
          role="group"
          aria-label="Choose assistant"
        >
          {(
            [
              ["symptoms", "Symptoms", Activity],
              ["meals", "Diet assistant", Leaf],
              ["booking", "Book a visit", CalendarDays],
            ] as const
          ).map(([key, label, Icon]) => (
            <button
              type="button"
              key={key}
              onClick={() => choose(key)}
              aria-pressed={
                active === key || (active === "weekly" && key === "meals")
              }
              className="rounded-full min-h-11 px-3 text-sm font-medium bg-slate-100 text-slate-700 aria-pressed:bg-blue-100 aria-pressed:text-blue-800"
            >
              <Icon size={17} />
              {label}
            </button>
          ))}
        </div>
      )}
      {entries.length === 0 ? (
        active === "symptoms" && (
          <div className="flex flex-col items-center gap-4 py-4 text-center sm:py-8">
            <div className="ai-orb">
              <Activity size={28} />
            </div>
            <h2 className="text-2xl font-semibold tracking-tight text-[#0f2544]">
              {choose
                ? "How can I help today?"
                : "What symptoms would you like to explore?"}
            </h2>
            <div className="flex flex-wrap justify-center gap-2">
              {(choose
                ? [
                    "I have a cough and fever",
                    "7-day food chart",
                    "Find a doctor",
                  ]
                : ["My head is pounding", "I have a cough and fever"]
              ).map((text) => (
                <button
                  key={text}
                  type="button"
                  onClick={() => {
                    onDraft(text);
                    input.current?.focus();
                  }}
                  className="rounded-full border border-slate-200 px-4 py-2 text-sm text-slate-600 hover:border-blue-300 hover:text-blue-700"
                >
                  {text}
                </button>
              ))}
            </div>
          </div>
        )
      ) : (
        <>
          <div
            ref={log}
            role="log"
            aria-label="Messages"
            className="max-h-[40dvh] space-y-4 overflow-y-auto py-3 text-sm leading-relaxed"
          >
            {entries.map(({ speaker, text, original }, i) => (
              <div
                key={i}
                className={`w-fit max-w-[90%] whitespace-pre-wrap rounded-2xl px-4 py-3 wrap-anywhere ${
                  speaker === "You"
                    ? "ml-auto rounded-br-sm bg-[#1246c8] text-white"
                    : "rounded-tl-sm bg-slate-50 text-[#0f2544]"
                }`}
              >
                <span className="sr-only">{speaker}: </span>
                <div dir="auto">{text}</div>
                {original && (
                  <details className="mt-2 text-xs">
                    <summary>Original English</summary>
                    {original}
                  </details>
                )}
              </div>
            ))}
            {busy && <p className="text-sm text-blue-700">{progress}</p>}
            {!busy && !draft && replies.length > 0 && (
              <div className="flex gap-2">
                {replies.map((text) => (
                  <button
                    type="button"
                    key={text}
                    onClick={() => onSend(text)}
                    className="rounded-full border border-blue-200 px-4 py-2 font-medium text-[#1246c8] hover:bg-blue-50"
                  >
                    {text}
                  </button>
                ))}
              </div>
            )}
          </div>
        </>
      )}
      {children}
      {choose && (
        <div ref={voice}>
          <SamVoice
            ref={voiceRef}
            language={language}
            change={changeLanguage}
            draft={draft}
            onDraft={onDraft}
            onSend={onSend}
            last={entries.at(-1)}
            busy={busy}
          />
        </div>
      )}
      <div className="composer bg-white flex items-center gap-2 rounded-2xl border border-slate-300 p-2 shadow-sm focus-within:border-blue-500 focus-within:ring-2 focus-within:ring-blue-100">
        <textarea
          id="agent-message"
          dir="auto"
          aria-label="Message the assistant"
          rows={2}
          ref={input}
          maxLength={600}
          value={draft}
          onChange={(e) => onDraft(e.target.value)}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              if (draft.trim()) onSend(draft);
            }
          }}
          placeholder={
            choose
              ? "Ask about symptoms, meals or visits…"
              : entries.length
                ? "Add or correct a symptom…"
                : "Describe a fictional example…"
          }
          className="min-w-0 flex-1 resize-none p-2 text-base text-[#0f2544] outline-none"
        />
        <button
          type="button"
          aria-label="Send message"
          disabled={!draft.trim()}
          onClick={() => onSend(draft)}
          className="grid size-11 shrink-0 place-items-center rounded-full bg-[#1246c8] p-2.5 text-white hover:bg-blue-800 disabled:opacity-40"
        >
          <ArrowUp size={19} />
        </button>
      </div>
    </>
  );
}
