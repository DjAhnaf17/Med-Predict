"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AudioLines, Mic, Play, Square, Volume2 } from "lucide-react";
import { languages, type Language } from "@/lib/sam";
import type { ChatEntry } from "./SymptomChat";

interface Recognition {
  lang: string;
  start(): void;
  abort(): void;
  onresult: (event: {
    results: ArrayLike<ArrayLike<{ transcript: string }>>;
  }) => void;
  onerror: (event: { error: string }) => void;
  onend: () => void;
}
type SpeechWindow = Window & {
  SpeechRecognition?: new () => Recognition;
  webkitSpeechRecognition?: new () => Recognition;
};

export function SamVoice({
  language,
  change,
  draft,
  onDraft,
  last,
  busy,
}: {
  language: Language;
  change: (language: Language) => void;
  draft: string;
  onDraft: (value: string) => void;
  last?: ChatEntry;
  busy: boolean;
}) {
  const [automatic, enable] = useState(false);
  const [phase, setPhase] = useState<
    "Ready" | "Listening" | "Preparing" | "Speaking"
  >("Ready");
  const [notice, notify] = useState("");
  const panel = useRef<HTMLDivElement>(null);
  const current = useRef<AbortController | null>(null);
  const previous = useRef(last);
  const stop = useCallback(() => {
    current.current?.abort();
    current.current = null;
    setPhase("Ready");
  }, []);

  const play = useCallback(
    async (text?: string) => {
      stop();
      notify("");
      const controller = new AbortController();
      current.current = controller;
      const { signal } = controller;
      const player = new Audio();
      let url = "";
      signal.addEventListener("abort", () => {
        player.pause();
        if (url) URL.revokeObjectURL(url);
      });
      setPhase("Preparing");
      try {
        if (text) {
          const result = await fetch("/api/sam", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "speak", text, language }),
            signal,
          });
          if (!result.ok) throw Error();
          const blob = await result.blob();
          if (signal.aborted) return;
          url = URL.createObjectURL(blob);
        }
        player.src = url || "/sam/" + language + ".wav";
        player.onended = () => {
          if (!signal.aborted) stop();
        };
        player.onerror = () => {
          if (!signal.aborted) {
            stop();
            notify("Audio unavailable. You can still read the chat.");
          }
        };
        await player.play();
        if (!signal.aborted) setPhase("Speaking");
      } catch {
        if (!signal.aborted) {
          stop();
          notify("Couldn’t play audio. Try again or read the chat.");
        }
      }
    },
    [language, stop],
  );

  function listen() {
    stop();
    const browser = window as SpeechWindow;
    const Engine = browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
    if (!Engine) {
      notify(
        "Voice input is unavailable in this browser. Type your message below.",
      );
      return;
    }
    const controller = new AbortController();
    current.current = controller;
    const { signal } = controller;
    try {
      const mic = new Engine();
      mic.lang = languages[language].locale;
      signal.addEventListener("abort", () => mic.abort());
      mic.onresult = (event) => {
        if (signal.aborted) return;
        const text = [draft.trim(), event.results[0][0].transcript]
          .filter(Boolean)
          .join(" ");
        if (text.length > 600)
          notify("Message too long. Try a shorter recording.");
        else {
          onDraft(text);
          notify("Check the transcript before sending.");
        }
        stop();
      };
      mic.onerror = (event) => {
        if (signal.aborted) return;
        notify(
          event.error === "not-allowed"
            ? "Allow microphone access or type below."
            : "Couldn’t hear you. Try again or type below.",
        );
        stop();
      };
      mic.onend = () => {
        if (!signal.aborted) stop();
      };
      notify("");
      setPhase("Listening");
      mic.start();
    } catch {
      stop();
      notify("Microphone unavailable. Type your message below.");
    }
  }

  useEffect(() => {
    const root = panel.current!;
    const dialog = root.closest("dialog");
    const wrapper = root.closest(".companion-chat");
    const quiet = () => {
      stop();
      enable(false);
    };
    const hide = () => {
      if (document.hidden || wrapper?.hasAttribute("hidden")) quiet();
    };
    const observer = new MutationObserver(hide);
    if (wrapper)
      observer.observe(wrapper, {
        attributes: true,
        attributeFilter: ["hidden"],
      });
    dialog?.addEventListener("close", quiet);
    document.addEventListener("visibilitychange", hide);
    return () => {
      observer.disconnect();
      dialog?.removeEventListener("close", quiet);
      document.removeEventListener("visibilitychange", hide);
      current.current?.abort();
    };
  }, [stop]);

  useEffect(() => {
    if (last === previous.current) return;
    previous.current = last;
    const frame = requestAnimationFrame(() => {
      stop();
      notify("");
      if (
        automatic &&
        last?.speaker === "Assistant" &&
        (last.language ?? "English") === language &&
        !document.hidden &&
        panel.current?.getClientRects().length
      )
        void play(last.text);
    });
    return () => cancelAnimationFrame(frame);
  }, [last, automatic, language, play, stop]);

  useEffect(() => {
    if (!busy && phase !== "Listening") return;
    const field = panel.current?.closest("fieldset");
    const cancel = () => stop();
    field?.addEventListener("input", cancel);
    const frame = busy ? requestAnimationFrame(stop) : 0;
    return () => {
      cancelAnimationFrame(frame);
      field?.removeEventListener("input", cancel);
    };
  }, [busy, phase, stop]);

  return (
    <div className="sam-voice" ref={panel}>
      <div className="sam-console">
        <span className="companion-orb" aria-hidden>
          <AudioLines size={22} />
        </span>
        <strong>
          Sam <small aria-live="polite">{phase}</small>
        </strong>
        <span className="sam-wave" aria-hidden data-active={phase !== "Ready"}>
          {Array.from({ length: 13 }, (_, i) => (
            <i
              key={i}
              style={{
                animationDelay: -i * 0.12 + "s",
                height: 8 + 14 * Math.sin(i * 1.2) ** 2 + "px",
              }}
            />
          ))}
        </span>
        <select
          aria-label="Sam language"
          value={language}
          onChange={(e) => {
            stop();
            notify("");
            change(e.target.value as Language);
          }}
        >
          <option value="English">English</option>
          <option value="Hindi">हिन्दी</option>
          <option value="Urdu" lang="ur" dir="rtl">
            اردو
          </option>
          <option value="Tamil">தமிழ்</option>
        </select>
      </div>
      <div className="sam-controls">
        {phase === "Ready" ? (
          <>
            <button type="button" onClick={listen}>
              <Mic size={16} />
              Talk
            </button>
            <button type="button" onClick={() => play()}>
              <Play size={15} />
              Preview
            </button>
            {last?.speaker === "Assistant" &&
              (last.language ?? "English") === language && (
                <button type="button" onClick={() => play(last.text)}>
                  <Volume2 size={16} />
                  Replay
                </button>
              )}
          </>
        ) : (
          <button type="button" onClick={stop}>
            <Square size={16} />
            Stop
          </button>
        )}
        <label>
          <input
            type="checkbox"
            checked={automatic}
            onChange={(e) => {
              stop();
              enable(e.target.checked);
            }}
          />{" "}
          Speak replies
        </label>
      </div>
      <p>
        Browser voice input may use a remote service. Gemini processes text for
        translation and spoken replies. Use fictional examples.
      </p>
      {notice && <p role="status">{notice}</p>}
    </div>
  );
}
