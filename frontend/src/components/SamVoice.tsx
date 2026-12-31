"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AudioLines, Mic, Play, Repeat, Square, Volume2, VolumeX } from "lucide-react";
import { languages, type Language } from "@/lib/sam";
import type { ChatEntry } from "./SymptomChat";
import { startDictation, type SpeechWindow } from "@/lib/dictation";

const AUTO_SPEAK_KEY = "sam_auto_speak_v1";
const AUTO_LISTEN_KEY = "sam_auto_listen_v1";
const BAR_COUNT = 19;

// 1-sample silent WAV used solely to unlock Chrome/Safari autoplay on user gesture.
const SILENT_WAV =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

type Phase = "Ready" | "Listening" | "Finishing" | "Preparing" | "Speaking";

const PHASE_LABEL: Record<Phase, string> = {
  Ready: "Ready to talk",
  Listening: "Listening…",
  Finishing: "Sending…",
  Preparing: "Thinking…",
  Speaking: "Speaking…",
};

function readBoolPref(key: string, fallback: boolean): boolean {
  if (typeof window === "undefined") return fallback;
  try {
    const val = localStorage.getItem(key);
    if (val === "true") return true;
    if (val === "false") return false;
  } catch {}
  return fallback;
}

export function SamVoice({
  language,
  change,
  draft,
  onDraft,
  onSend,
  last,
  busy,
}: {
  language: Language;
  change: (language: Language) => void;
  draft: string;
  onDraft: (value: string) => void;
  onSend: (text: string) => void;
  last?: ChatEntry;
  busy: boolean;
}) {
  const [automatic, setAutomatic] = useState<boolean>(true);
  const [autoListen, setAutoListen] = useState<boolean>(false);
  const [phase, setPhase] = useState<Phase>("Ready");
  const [notice, notify] = useState("");
  const [autoplayBlocked, setAutoplayBlocked] = useState(false);

  const panelRef = useRef<HTMLDivElement>(null);
  const currentRef = useRef<AbortController | null>(null);
  const finishListeningRef = useRef<(() => void) | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const unlockedRef = useRef<boolean>(false);
  const lastSpokenKeyRef = useRef<string>("");
  const followUpTimerRef = useRef<number>(0);

  // Latest-value refs so async playback & dictation never cancel on unrelated re-renders.
  const phaseRef = useRef<Phase>("Ready");
  const automaticRef = useRef<boolean>(true);
  const autoListenRef = useRef<boolean>(false);
  const draftRef = useRef<string>(draft);
  const languageRef = useRef<Language>(language);
  const onDraftRef = useRef(onDraft);
  const onSendRef = useRef(onSend);
  const playRef = useRef<(text?: string, fromAuto?: boolean) => Promise<void>>(
    async () => {},
  );
  const listenRef = useRef<() => void>(() => {});

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);
  useEffect(() => {
    automaticRef.current = automatic;
  }, [automatic]);
  useEffect(() => {
    autoListenRef.current = autoListen;
  }, [autoListen]);
  useEffect(() => {
    draftRef.current = draft;
  }, [draft]);
  useEffect(() => {
    languageRef.current = language;
  }, [language]);
  useEffect(() => {
    onDraftRef.current = onDraft;
  }, [onDraft]);
  useEffect(() => {
    onSendRef.current = onSend;
  }, [onSend]);

  // Load persisted voice preferences after mount (SSR-safe).
  useEffect(() => {
    queueMicrotask(() => {
      const autoVal = readBoolPref(AUTO_SPEAK_KEY, true);
      const listenVal = readBoolPref(AUTO_LISTEN_KEY, false);
      automaticRef.current = autoVal;
      autoListenRef.current = listenVal;
      setAutomatic(autoVal);
      setAutoListen(listenVal);
    });
  }, []);

  // Direct native <audio> element — never hijacked by AudioContext so it can never be muted.
  const ensureAudioElement = useCallback((): HTMLAudioElement => {
    if (!audioRef.current) {
      const el = new Audio();
      el.preload = "auto";
      audioRef.current = el;
    }
    return audioRef.current;
  }, []);

  // Unlock browser autoplay silently on any direct user interaction inside the chat.
  const unlockAudio = useCallback(() => {
    if (unlockedRef.current) return;
    try {
      const el = ensureAudioElement();
      el.src = SILENT_WAV;
      el.muted = true;
      const p = el.play();
      if (p) {
        void p
          .then(() => {
            el.pause();
            el.muted = false;
            el.currentTime = 0;
            unlockedRef.current = true;
            setAutoplayBlocked(false);
          })
          .catch(() => {
            el.muted = false;
          });
      }
    } catch {}
  }, [ensureAudioElement]);

  const stop = useCallback(() => {
    if (followUpTimerRef.current) {
      window.clearTimeout(followUpTimerRef.current);
      followUpTimerRef.current = 0;
    }
    currentRef.current?.abort();
    currentRef.current = null;
    finishListeningRef.current = null;
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
    }
    phaseRef.current = "Ready";
    setPhase("Ready");
  }, []);

  const listen = useCallback(() => {
    unlockAudio();
    stop();
    const browser = window as SpeechWindow;
    const Engine = browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
    if (!Engine) {
      notify(
        "Voice input is unavailable in this browser. Type your message below.",
      );
      return;
    }
    const lang = languageRef.current;
    const controller = new AbortController();
    currentRef.current = controller;
    const handsFree = autoListenRef.current;
    notify(
      handsFree
        ? "Speak naturally — Sam will send automatically after a short pause."
        : "Listening… tap Stop when you’re done, then review and send.",
    );
    phaseRef.current = "Listening";
    setPhase("Listening");
    finishListeningRef.current = startDictation(
      Engine,
      languages[lang].locale,
      draftRef.current,
      controller.signal,
      (val) => onDraftRef.current(val),
      (message, transcript) => {
        stop();
        // In hands-free Follow-up mode, auto-send captured speech right to Sam!
        if (autoListenRef.current && transcript && transcript.trim().length > 0) {
          notify("");
          onSendRef.current(transcript.trim());
        } else {
          notify(message);
        }
      },
      handsFree ? { autoStopAfterSilenceMs: 1800 } : undefined,
    );
  }, [stop, unlockAudio]);

  const play = useCallback(
    async (text?: string, fromAuto = false) => {
      stop();
      notify("");
      setAutoplayBlocked(false);
      const lang = languageRef.current;
      const controller = new AbortController();
      currentRef.current = controller;
      const { signal } = controller;
      const player = ensureAudioElement();
      let url = "";

      const onAbort = () => {
        player.pause();
        player.onended = null;
        player.onerror = null;
        if (url) URL.revokeObjectURL(url);
      };
      signal.addEventListener("abort", onAbort, { once: true });

      phaseRef.current = "Preparing";
      setPhase("Preparing");
      try {
        if (text) {
          const result = await fetch("/api/sam", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "speak", text, language: lang }),
            signal,
          });
          if (!result.ok) throw Error("TTS unavailable");
          const blob = await result.blob();
          if (signal.aborted) return;
          url = URL.createObjectURL(blob);
        }

        player.muted = false;
        player.volume = 1;
        player.src = url || "/sam/" + lang + ".wav";
        player.currentTime = 0;

        player.onended = () => {
          if (signal.aborted) return;
          const shouldFollowUp =
            fromAuto && autoListenRef.current && !document.hidden;
          stop();
          if (url) URL.revokeObjectURL(url);
          if (shouldFollowUp) {
            followUpTimerRef.current = window.setTimeout(() => {
              if (phaseRef.current === "Ready" && !document.hidden) {
                listenRef.current();
              }
            }, 350);
          }
        };

        player.onerror = () => {
          if (!signal.aborted) {
            stop();
            notify("Audio unavailable. You can still read the chat.");
          }
        };

        await player.play();
        if (!signal.aborted) {
          unlockedRef.current = true;
          phaseRef.current = "Speaking";
          setPhase("Speaking");
        }
      } catch (err) {
        if (signal.aborted) return;
        stop();
        const name = err instanceof Error ? err.name : "";
        if (name === "NotAllowedError" && fromAuto) {
          setAutoplayBlocked(true);
          notify("Browser blocked auto-play. Tap Replay once to hear Sam.");
        } else {
          notify("Couldn’t play audio. Try Replay or read the chat.");
        }
      }
    },
    [ensureAudioElement, stop],
  );

  // Keep latest callbacks in refs so auto-speak effect NEVER cancels on re-render.
  useEffect(() => {
    playRef.current = play;
    listenRef.current = listen;
  }, [play, listen]);

  function toggleAutomatic(next: boolean) {
    unlockAudio();
    automaticRef.current = next;
    setAutomatic(next);
    try {
      localStorage.setItem(AUTO_SPEAK_KEY, String(next));
    } catch {}
    if (!next) {
      stop();
      setAutoplayBlocked(false);
    } else if (
      last?.speaker === "Assistant" &&
      (last.language ?? "English") === language &&
      phaseRef.current === "Ready"
    ) {
      void play(last.text, false);
    }
  }

  function toggleAutoListen(next: boolean) {
    unlockAudio();
    autoListenRef.current = next;
    setAutoListen(next);
    try {
      localStorage.setItem(AUTO_LISTEN_KEY, String(next));
    } catch {}
    if (next && !automaticRef.current) {
      automaticRef.current = true;
      setAutomatic(true);
      try {
        localStorage.setItem(AUTO_SPEAK_KEY, "true");
      } catch {}
    }
  }

  // Stop active audio cleanly when dialog closes or tab hides — without wiping preferences.
  useEffect(() => {
    const root = panelRef.current;
    if (!root) return;
    const dialog = root.closest("dialog");
    const wrapper = root.closest(".companion-chat");
    const quiet = () => {
      stop();
      notify("");
    };
    const hide = () => {
      if (document.hidden || wrapper?.hasAttribute("hidden")) quiet();
    };
    const observer = new MutationObserver(hide);
    if (wrapper) {
      observer.observe(wrapper, {
        attributes: true,
        attributeFilter: ["hidden"],
      });
    }
    dialog?.addEventListener("close", quiet);
    document.addEventListener("visibilitychange", hide);
    return () => {
      observer.disconnect();
      dialog?.removeEventListener("close", quiet);
      document.removeEventListener("visibilitychange", hide);
      stop();
    };
  }, [stop]);

  // Unlock autoplay on any click/key inside the chat fieldset (Send, Enter, Talk, etc.).
  useEffect(() => {
    const field = panelRef.current?.closest("fieldset");
    if (!field) return;
    const onGesture = () => unlockAudio();
    field.addEventListener("pointerdown", onGesture, true);
    field.addEventListener("keydown", onGesture, true);
    return () => {
      field.removeEventListener("pointerdown", onGesture, true);
      field.removeEventListener("keydown", onGesture, true);
    };
  }, [unlockAudio]);

  // Rock-solid auto-speak: depends ONLY on [last, language] so unrelated renders NEVER cancel it.
  useEffect(() => {
    if (!last || last.speaker !== "Assistant") return;
    const msgLang = last.language ?? "English";
    if (msgLang !== language) return;
    const key = `${msgLang}::${last.text}`;
    if (key === lastSpokenKeyRef.current) return;
    lastSpokenKeyRef.current = key;

    if (
      !automaticRef.current ||
      document.hidden ||
      !panelRef.current?.getClientRects().length
    ) {
      return;
    }

    // Fire directly via ref without a cancellable timeout race.
    void playRef.current(last.text, true);
  }, [last, language]);

  // Only stop active listening when a new message starts submitting.
  useEffect(() => {
    if (busy && phaseRef.current === "Listening") {
      queueMicrotask(stop);
    }
  }, [busy, stop]);

  const canReplay =
    last?.speaker === "Assistant" && (last.language ?? "English") === language;
  const activeVisualState =
    phase !== "Ready" ? phase.toLowerCase() : busy ? "preparing" : "ready";

  return (
    <div
      className="sam-voice"
      ref={panelRef}
      data-state={activeVisualState}
      data-busy={busy ? "true" : "false"}
    >
      <div className="sam-aurora-border" aria-hidden />

      <div className="sam-inner">
        <div className="sam-console">
          <button
            type="button"
            className="sam-siri-orb"
            onClick={() => {
              if (phase === "Ready") listen();
              else if (phase === "Listening") {
                setPhase("Finishing");
                finishListeningRef.current?.();
              } else {
                stop();
              }
            }}
            aria-label={
              phase === "Listening"
                ? "Stop listening"
                : phase === "Speaking"
                  ? "Stop speaking"
                  : "Talk to Sam"
            }
          >
            <span className="sam-orb-halo" aria-hidden />
            <span className="sam-orb-core" aria-hidden>
              <span className="sam-orb-lobe sam-lobe-1" />
              <span className="sam-orb-lobe sam-lobe-2" />
              <span className="sam-orb-lobe sam-lobe-3" />
              <span className="sam-orb-gloss" />
              <AudioLines size={19} className="sam-orb-icon" />
            </span>
          </button>

          <div className="sam-identity">
            <div className="sam-name-row">
              <strong>Sam</strong>
              <span className="sam-status-pill" aria-live="polite">
                <i className="sam-status-dot" aria-hidden />
                {busy && phase === "Ready" ? "Thinking…" : PHASE_LABEL[phase]}
              </span>
            </div>
            <span className="sam-sub">
              Voice AI · {language}
              {autoListen ? " · Hands-free" : ""}
            </span>
          </div>

          <span
            className="sam-wave"
            aria-hidden
            data-active={phase !== "Ready" || busy ? "true" : "false"}
          >
            {Array.from({ length: BAR_COUNT }, (_, i) => {
              const center = (BAR_COUNT - 1) / 2;
              const env = 1 - Math.abs(i - center) / (center + 1.5);
              return (
                <i
                  key={i}
                  style={{
                    animationDelay: `${(-i * 0.09).toFixed(2)}s`,
                    height: `${Math.round(8 + 20 * env)}px`,
                  }}
                />
              );
            })}
          </span>

          <select
            aria-label="Sam language"
            value={language}
            onChange={(e) => {
              unlockAudio();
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
              <button
                type="button"
                className="sam-btn-primary"
                onClick={listen}
              >
                <Mic size={15} />
                <span>Talk</span>
              </button>
              <button
                type="button"
                className="sam-btn-ghost"
                onClick={() => {
                  unlockAudio();
                  void play(undefined, false);
                }}
              >
                <Play size={14} />
                <span>Preview</span>
              </button>
              {canReplay && (
                <button
                  type="button"
                  className={
                    autoplayBlocked ? "sam-btn-highlight" : "sam-btn-ghost"
                  }
                  onClick={() => {
                    unlockAudio();
                    void play(last.text, false);
                  }}
                >
                  <Volume2 size={15} />
                  <span>Replay</span>
                </button>
              )}
            </>
          ) : (
            <button
              type="button"
              className="sam-btn-stop"
              disabled={phase === "Finishing"}
              onClick={() => {
                if (phase !== "Listening") return stop();
                setPhase("Finishing");
                finishListeningRef.current?.();
              }}
            >
              <Square size={14} />
              <span>{phase === "Listening" ? "Stop" : "Cancel"}</span>
            </button>
          )}

          <div className="sam-toggles">
            <button
              type="button"
              role="switch"
              aria-checked={automatic}
              onClick={() => toggleAutomatic(!automatic)}
              className="sam-toggle-pill"
            >
              {automatic ? <Volume2 size={13} /> : <VolumeX size={13} />}
              <span>Auto-speak</span>
            </button>
            <button
              type="button"
              role="switch"
              aria-checked={autoListen}
              onClick={() => toggleAutoListen(!autoListen)}
              className="sam-toggle-pill"
              title="Automatically send speech after a pause and listen again after Sam replies"
            >
              <Repeat size={13} />
              <span>Follow-up</span>
            </button>
          </div>
        </div>

        <p className="sam-caption">
          Browser voice input may use a remote service. Gemini powers natural
          chat, translation &amp; speech. Use fictional examples.
        </p>
        {notice && (
          <p role="status" className="sam-notice">
            {notice}
          </p>
        )}
      </div>
    </div>
  );
}
