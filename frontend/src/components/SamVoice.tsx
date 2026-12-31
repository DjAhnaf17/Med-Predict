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
  Finishing: "Wrapping up…",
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
  const [automatic, setAutomatic] = useState<boolean>(true);
  const [autoListen, setAutoListen] = useState<boolean>(false);
  const [phase, setPhase] = useState<Phase>("Ready");
  const [notice, notify] = useState("");
  const [autoplayBlocked, setAutoplayBlocked] = useState(false);

  const panelRef = useRef<HTMLDivElement>(null);
  const barsRef = useRef<(HTMLElement | null)[]>([]);
  const currentRef = useRef<AbortController | null>(null);
  const finishListeningRef = useRef<(() => void) | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const sourceConnectedRef = useRef<boolean>(false);
  const rafRef = useRef<number>(0);
  const unlockedRef = useRef<boolean>(false);
  const lastSpokenKeyRef = useRef<string>("");
  const followUpTimerRef = useRef<number>(0);
  const phaseRef = useRef<Phase>("Ready");
  const automaticRef = useRef<boolean>(true);
  const autoListenRef = useRef<boolean>(false);
  const draftRef = useRef<string>(draft);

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

  // Load persisted voice preferences after mount (SSR-safe).
  useEffect(() => {
    queueMicrotask(() => {
      setAutomatic(readBoolPref(AUTO_SPEAK_KEY, true));
      setAutoListen(readBoolPref(AUTO_LISTEN_KEY, false));
    });
  }, []);

  const resetVisualizer = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    const root = panelRef.current;
    if (root) root.style.setProperty("--sam-level", "0");
    for (let i = 0; i < BAR_COUNT; i++) {
      const bar = barsRef.current[i];
      if (bar) bar.style.transform = "";
    }
  }, []);

  const ensureAudioElement = useCallback((): HTMLAudioElement => {
    if (!audioRef.current) {
      const el = new Audio();
      el.preload = "auto";
      el.crossOrigin = "anonymous";
      audioRef.current = el;
    }
    return audioRef.current;
  }, []);

  const startOutputVisualizer = useCallback(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    try {
      const el = ensureAudioElement();
      if (!audioCtxRef.current) {
        const Ctx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext })
            .webkitAudioContext;
        if (!Ctx) return;
        audioCtxRef.current = new Ctx();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === "suspended") {
        void ctx.resume().catch(() => {});
      }
      if (!analyserRef.current) {
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 64;
        analyser.smoothingTimeConstant = 0.72;
        analyserRef.current = analyser;
      }
      if (!sourceConnectedRef.current && analyserRef.current) {
        const source = ctx.createMediaElementSource(el);
        source.connect(analyserRef.current);
        analyserRef.current.connect(ctx.destination);
        sourceConnectedRef.current = true;
      }

      const analyser = analyserRef.current;
      if (!analyser) return;
      const bins = new Uint8Array(analyser.frequencyBinCount);

      const tick = () => {
        if (phaseRef.current !== "Speaking") {
          resetVisualizer();
          return;
        }
        analyser.getByteFrequencyData(bins);
        let energy = 0;
        const center = (BAR_COUNT - 1) / 2;
        for (let i = 0; i < BAR_COUNT; i++) {
          const dist = Math.abs(i - center) / center;
          const binIdx = Math.min(bins.length - 1, Math.floor(dist * (bins.length * 0.65)));
          const val = (bins[binIdx] ?? 0) / 255;
          energy += val;
          const bar = barsRef.current[i];
          if (bar) {
            const scale = Math.max(0.24, Math.min(1.85, 0.24 + val * 1.55 * (1 - dist * 0.22)));
            bar.style.transform = `scaleY(${scale.toFixed(3)})`;
          }
        }
        const avg = Math.min(1, energy / Math.max(1, BAR_COUNT) * 1.85);
        panelRef.current?.style.setProperty("--sam-level", avg.toFixed(3));
        rafRef.current = requestAnimationFrame(tick);
      };
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      rafRef.current = requestAnimationFrame(tick);
    } catch {
      // Fallback gracefully to pure CSS harmonic wave animation.
    }
  }, [ensureAudioElement, resetVisualizer]);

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
      if (audioCtxRef.current?.state === "suspended") {
        void audioCtxRef.current.resume().catch(() => {});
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
    resetVisualizer();
    setPhase("Ready");
  }, [resetVisualizer]);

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
    const controller = new AbortController();
    currentRef.current = controller;
    notify("Listening… tap Stop when you’re done, then review and send.");
    setPhase("Listening");
    finishListeningRef.current = startDictation(
      Engine,
      languages[language].locale,
      draftRef.current,
      controller.signal,
      onDraft,
      (message) => {
        stop();
        notify(message);
      },
    );
  }, [language, onDraft, stop, unlockAudio]);

  const play = useCallback(
    async (text?: string, fromAuto = false) => {
      stop();
      notify("");
      setAutoplayBlocked(false);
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

      setPhase("Preparing");
      try {
        if (text) {
          const result = await fetch("/api/sam", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "speak", text, language }),
            signal,
          });
          if (!result.ok) throw Error("TTS unavailable");
          const blob = await result.blob();
          if (signal.aborted) return;
          url = URL.createObjectURL(blob);
        }

        player.muted = false;
        player.src = url || "/sam/" + language + ".wav";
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
                listen();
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
          setPhase("Speaking");
          startOutputVisualizer();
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
    [ensureAudioElement, language, listen, startOutputVisualizer, stop],
  );

  function toggleAutomatic(next: boolean) {
    unlockAudio();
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
      // Immediately reward enabling Speak replies by reading the latest reply.
      void play(last.text, false);
    }
  }

  function toggleAutoListen(next: boolean) {
    unlockAudio();
    setAutoListen(next);
    try {
      localStorage.setItem(AUTO_LISTEN_KEY, String(next));
    } catch {}
    if (next && !automatic) {
      setAutomatic(true);
      try {
        localStorage.setItem(AUTO_SPEAK_KEY, "true");
      } catch {}
    }
  }

  // Stop active audio cleanly when dialog closes or tab hides — without wiping preferences!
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
      if (audioCtxRef.current) {
        void audioCtxRef.current.close().catch(() => {});
        audioCtxRef.current = null;
        analyserRef.current = null;
        sourceConnectedRef.current = false;
      }
    };
  }, [stop]);

  // Unlock autoplay whenever the user interacts anywhere inside the chat fieldset (e.g., clicks Send / hits Enter).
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

  // Reliable auto-speak trigger keyed by assistant message identity (fixes rAF/busy cancellation race).
  useEffect(() => {
    if (!last || last.speaker !== "Assistant") return;
    const key = `${last.language ?? "English"}::${last.text}`;
    if (key === lastSpokenKeyRef.current) return;
    lastSpokenKeyRef.current = key;

    if (
      !automaticRef.current ||
      (last.language ?? "English") !== language ||
      document.hidden ||
      !panelRef.current?.getClientRects().length
    ) {
      return;
    }

    const timer = window.setTimeout(() => {
      void play(last.text, true);
    }, 60);
    return () => window.clearTimeout(timer);
  }, [last, language, play]);

  // Stop active listening/speaking only when a new turn starts sending.
  useEffect(() => {
    if (busy && (phaseRef.current === "Listening" || phaseRef.current === "Speaking")) {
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
      {/* Animated Siri-style ambient border shimmer */}
      <div className="sam-aurora-border" aria-hidden />

      <div className="sam-inner">
        <div className="sam-console">
          {/* Multi-layered Siri luminous plasma orb */}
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

          {/* 19-bar fluid spectrum waveform (live Web Audio when speaking) */}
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
                  ref={(el) => {
                    barsRef.current[i] = el;
                  }}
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
              title="Automatically listen again after Sam finishes speaking"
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
