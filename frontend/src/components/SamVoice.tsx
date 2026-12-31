"use client";

import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import {
  AudioLines,
  Mic,
  Play,
  Repeat,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
  Zap,
} from "lucide-react";
import { languages, type Language } from "@/lib/sam";
import type { ChatEntry } from "./SymptomChat";
import { startDictation, type SpeechWindow } from "@/lib/dictation";

const AUTO_SPEAK_KEY = "sam_auto_speak_v2";
const AUTO_LISTEN_KEY = "sam_auto_listen_v1";
const VOICE_MODE_KEY = "sam_voice_mode_v1";
const BAR_COUNT = 19;

// Tiny valid silent WAV used solely to unlock browser autoplay inside a user gesture.
const SILENT_WAV =
  "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";

export type VoiceMode = "instant" | "hd";
type Phase = "Ready" | "Listening" | "Finishing" | "Preparing" | "Speaking";

const PHASE_LABEL: Record<Phase, string> = {
  Ready: "Ready to talk",
  Listening: "Listening…",
  Finishing: "Sending…",
  Preparing: "Thinking…",
  Speaking: "Speaking…",
};

export interface SamVoiceHandle {
  /** Must be called synchronously inside a click/keydown gesture (e.g. Send). */
  unlock: () => void;
  /** Returns current voice speed mode so chat can fetch synchronized HD audio in one call. */
  getMode: () => VoiceMode;
  /** Speak a newly arrived reply immediately (zero delay in Instant mode, or synced base64 WAV in HD). */
  speakReply: (text: string, lang: Language, audioBase64?: string | null) => void;
}

function readBoolPref(key: string, fallback: boolean): boolean {
  if (typeof window === "undefined") return fallback;
  try {
    const val = localStorage.getItem(key);
    if (val === "true") return true;
    if (val === "false") return false;
  } catch {}
  return fallback;
}

function readModePref(): VoiceMode {
  if (typeof window === "undefined") return "instant";
  try {
    const val = localStorage.getItem(VOICE_MODE_KEY);
    if (val === "hd" || val === "instant") return val;
  } catch {}
  // Default to Instant so text and voice fire simultaneously with 0ms gap.
  return "instant";
}

const INDIAN_FEMALE_VOICES = [
  "veena",
  "lekha",
  "neerja",
  "aditi",
  "heera",
  "kavya",
  "ananya",
  "swara",
  "shruti",
  "pallavi",
  "kalpana",
  "priya",
  "isha",
  "uzma",
  "sana",
];

const NATURAL_FEMALE_VOICES = [
  "google uk english female",
  "google हिन्दी",
  "google தமிழ்",
  "google اردو",
  "samantha",
  "karen",
  "moira",
  "tessa",
  "serena",
  "kate",
  "victoria",
  "fiona",
  "susan",
  "ava",
  "allison",
  "aria",
  "jenny",
  "sonia",
  "libby",
  "natasha",
  "zira",
  "hazel",
  "catherine",
  "martha",
  "nicky",
  "sandy",
  "shelley",
  "flo",
];

const KNOWN_MALE_VOICES =
  /\b(rishi|daniel|alex|fred|oliver|arthur|gordon|thomas|mark|david|george|james|richard|guy|ryan|aaron|reed|rocko|eddy|grandpa|albert|ralph|bruce|junior|male|prabhat|madhur|mohan|valluvar|asad|salman|ravi|hemant|kunal|deepak)\b/i;

function pickBestVoice(
  voices: SpeechSynthesisVoice[],
  locale: string,
): { voice?: SpeechSynthesisVoice; likelyMale: boolean } {
  const prefix = locale.split("-")[0].toLowerCase();
  const sameLocale = voices.filter(
    (v) => v.lang?.toLowerCase() === locale.toLowerCase(),
  );
  const sameLang = voices.filter((v) =>
    v.lang?.toLowerCase().startsWith(prefix),
  );
  if (sameLang.length === 0) return { likelyMale: false };

  const matchList = (pool: SpeechSynthesisVoice[], names: string[]) =>
    pool.find((v) => {
      const n = v.name.toLowerCase();
      return !KNOWN_MALE_VOICES.test(n) && names.some((f) => n.includes(f));
    });

  // 1. Prefer Indian female voices first (exact locale or same language).
  const indian =
    matchList(sameLocale, INDIAN_FEMALE_VOICES) ??
    matchList(sameLang, INDIAN_FEMALE_VOICES);
  if (indian) return { voice: indian, likelyMale: false };

  // 2. Prefer high-quality female voices across the whole language (avoids macOS en-IN Rishi male!).
  const female =
    matchList(sameLocale, NATURAL_FEMALE_VOICES) ??
    matchList(sameLang, NATURAL_FEMALE_VOICES) ??
    sameLang.find(
      (v) =>
        /female|woman|girl/i.test(v.name) && !KNOWN_MALE_VOICES.test(v.name),
    );
  if (female) return { voice: female, likelyMale: false };

  // 3. Any non-male voice in the same locale/language.
  const nonMale =
    sameLocale.find((v) => !KNOWN_MALE_VOICES.test(v.name)) ??
    sameLang.find((v) => !KNOWN_MALE_VOICES.test(v.name));
  if (nonMale) return { voice: nonMale, likelyMale: false };

  return { voice: sameLocale[0] ?? sameLang[0], likelyMale: true };
}

function base64WavToBlobUrl(b64: string): string {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
}

export const SamVoice = forwardRef<
  SamVoiceHandle,
  {
    language: Language;
    change: (language: Language) => void;
    draft: string;
    onDraft: (value: string) => void;
    onSend: (text: string) => void;
    last?: ChatEntry;
    busy: boolean;
  }
>(function SamVoice(
  { language, change, draft, onDraft, onSend, last, busy },
  ref,
) {
  const [automatic, setAutomatic] = useState<boolean>(true);
  const [autoListen, setAutoListen] = useState<boolean>(false);
  const [voiceMode, setVoiceMode] = useState<VoiceMode>("instant");
  const [phase, setPhase] = useState<Phase>("Ready");
  const [notice, notify] = useState("");
  const [autoplayBlocked, setAutoplayBlocked] = useState(false);

  const panelRef = useRef<HTMLDivElement>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const currentRef = useRef<AbortController | null>(null);
  const finishListeningRef = useRef<(() => void) | null>(null);
  const unlockedRef = useRef<boolean>(false);
  const unlockingRef = useRef<boolean>(false);
  const activeUrlRef = useRef<string>("");
  const followUpTimerRef = useRef<number>(0);

  const phaseRef = useRef<Phase>("Ready");
  const automaticRef = useRef<boolean>(true);
  const autoListenRef = useRef<boolean>(false);
  const voiceModeRef = useRef<VoiceMode>("instant");
  const draftRef = useRef<string>(draft);
  const languageRef = useRef<Language>(language);
  const onDraftRef = useRef(onDraft);
  const onSendRef = useRef(onSend);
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
    voiceModeRef.current = voiceMode;
  }, [voiceMode]);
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

  // Restore persisted preferences and warm up browser speech voices.
  useEffect(() => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.getVoices();
        const warm = () => {
          try {
            window.speechSynthesis.getVoices();
          } catch {}
        };
        window.speechSynthesis.addEventListener?.("voiceschanged", warm);
        queueMicrotask(() => {
          const autoVal = readBoolPref(AUTO_SPEAK_KEY, true);
          const listenVal = readBoolPref(AUTO_LISTEN_KEY, false);
          const modeVal = readModePref();
          automaticRef.current = autoVal;
          autoListenRef.current = listenVal;
          voiceModeRef.current = modeVal;
          setAutomatic(autoVal);
          setAutoListen(listenVal);
          setVoiceMode(modeVal);
        });
        return () => {
          window.speechSynthesis.removeEventListener?.("voiceschanged", warm);
        };
      } catch {}
    }
    queueMicrotask(() => {
      const autoVal = readBoolPref(AUTO_SPEAK_KEY, true);
      const listenVal = readBoolPref(AUTO_LISTEN_KEY, false);
      const modeVal = readModePref();
      automaticRef.current = autoVal;
      autoListenRef.current = listenVal;
      voiceModeRef.current = modeVal;
      setAutomatic(autoVal);
      setAutoListen(listenVal);
      setVoiceMode(modeVal);
    });
  }, []);

  const revokeActiveUrl = useCallback(() => {
    if (activeUrlRef.current) {
      URL.revokeObjectURL(activeUrlRef.current);
      activeUrlRef.current = "";
    }
  }, []);

  const stop = useCallback(() => {
    if (followUpTimerRef.current) {
      window.clearTimeout(followUpTimerRef.current);
      followUpTimerRef.current = 0;
    }
    currentRef.current?.abort();
    currentRef.current = null;
    finishListeningRef.current = null;
    const el = audioRef.current;
    if (el) {
      el.pause();
      el.onended = null;
      el.onerror = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {}
    }
    revokeActiveUrl();
    phaseRef.current = "Ready";
    setPhase("Ready");
  }, [revokeActiveUrl]);

  // Synchronously unlocks DOM <audio> once per session (zero AbortError race).
  const unlockAudio = useCallback(() => {
    if (
      unlockedRef.current ||
      unlockingRef.current ||
      phaseRef.current !== "Ready"
    ) {
      return;
    }
    const el = audioRef.current;
    if (!el) return;
    unlockingRef.current = true;
    try {
      el.muted = true;
      el.src = SILENT_WAV;
      const promise = el.play();
      if (promise) {
        void promise
          .then(() => {
            unlockingRef.current = false;
            if (phaseRef.current === "Ready") {
              el.pause();
              el.currentTime = 0;
            }
            el.muted = false;
            unlockedRef.current = true;
            setAutoplayBlocked(false);
          })
          .catch(() => {
            unlockingRef.current = false;
            el.muted = false;
          });
      } else {
        unlockingRef.current = false;
        el.muted = false;
      }
    } catch {
      unlockingRef.current = false;
      el.muted = false;
    }
  }, []);

  const scheduleFollowUp = useCallback(() => {
    if (!autoListenRef.current || document.hidden) return;
    followUpTimerRef.current = window.setTimeout(() => {
      if (phaseRef.current === "Ready" && !document.hidden) {
        listenRef.current();
      }
    }, 300);
  }, []);

  // Zero-latency simultaneous speech via native browser SpeechSynthesis (~0ms delay after text renders).
  const speakInstant = useCallback(
    (text: string, lang: Language, shouldFollowUp: boolean) => {
      if (typeof window === "undefined" || !("speechSynthesis" in window)) {
        return false;
      }
      try {
        stop();
        notify("");
        setAutoplayBlocked(false);
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = languages[lang].locale;
        const picked = pickBestVoice(
          window.speechSynthesis.getVoices?.() ?? [],
          languages[lang].locale,
        );
        // If voices haven't loaded yet, or only a male voice is installed (e.g. macOS en-IN Rishi),
        // defer to Sam's female Gemini Achernar voice rather than letting Chrome pick a male default.
        if (picked.likelyMale || !picked.voice) return false;
        utter.voice = picked.voice;
        utter.lang = picked.voice.lang || languages[lang].locale;
        utter.rate = 1.0;
        utter.pitch = 1.06;
        utter.onstart = () => {
          phaseRef.current = "Speaking";
          setPhase("Speaking");
        };
        utter.onend = () => {
          phaseRef.current = "Ready";
          setPhase("Ready");
          if (shouldFollowUp) scheduleFollowUp();
        };
        utter.onerror = (ev) => {
          if (ev.error === "canceled" || ev.error === "interrupted") return;
          phaseRef.current = "Ready";
          setPhase("Ready");
          setAutoplayBlocked(true);
          notify("Instant voice unavailable — tap Replay for HD voice.");
        };
        phaseRef.current = "Speaking";
        setPhase("Speaking");
        window.speechSynthesis.speak(utter);
        return true;
      } catch {
        return false;
      }
    },
    [scheduleFollowUp, stop],
  );

  // Play a ready-to-go base64 WAV (returned alongside text in HD mode) or fetch /api/sam (Replay/Preview).
  const playHd = useCallback(
    async (
      text?: string,
      fromAuto = false,
      overrideLang?: Language,
      preloadedBase64?: string | null,
    ) => {
      stop();
      notify("");
      setAutoplayBlocked(false);
      const lang = overrideLang ?? languageRef.current;
      const controller = new AbortController();
      currentRef.current = controller;
      const { signal } = controller;
      const player = audioRef.current;

      phaseRef.current = preloadedBase64 ? "Speaking" : "Preparing";
      setPhase(preloadedBase64 ? "Speaking" : "Preparing");

      try {
        let nextSrc = "/sam/" + lang + ".wav";
        if (preloadedBase64) {
          const url = base64WavToBlobUrl(preloadedBase64);
          activeUrlRef.current = url;
          nextSrc = url;
        } else if (text) {
          const result = await fetch("/api/sam", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "speak", text, language: lang }),
            signal,
          });
          if (!result.ok) throw new Error(`TTS_${result.status}`);
          const blob = await result.blob();
          if (signal.aborted) return;
          const url = URL.createObjectURL(blob);
          activeUrlRef.current = url;
          nextSrc = url;
        }

        if (!player) {
          if (text && speakInstant(text, lang, fromAuto)) return;
          throw new Error("NO_AUDIO_EL");
        }

        player.muted = false;
        player.volume = 1;
        player.src = nextSrc;

        player.onended = () => {
          if (signal.aborted) return;
          stop();
          if (fromAuto) scheduleFollowUp();
        };

        player.onerror = () => {
          if (signal.aborted) return;
          if (text && speakInstant(text, lang, fromAuto)) return;
          stop();
          notify("Audio unavailable. You can still read the chat.");
        };

        await player.play();
        if (!signal.aborted) {
          unlockedRef.current = true;
          phaseRef.current = "Speaking";
          setPhase("Speaking");
        }
      } catch (err) {
        if (signal.aborted) return;
        const name = err instanceof Error ? err.name : "";
        if (name === "NotAllowedError" && fromAuto) {
          stop();
          setAutoplayBlocked(true);
          notify("Tap Replay once to allow Sam’s voice in this browser.");
          return;
        }
        if (text && speakInstant(text, lang, fromAuto)) return;
        stop();
        notify("Couldn’t play audio. Tap Replay to retry.");
      }
    },
    [scheduleFollowUp, speakInstant, stop],
  );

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
        : "Listening… tap Stop when you’re done, then press Send.",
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

  useEffect(() => {
    listenRef.current = listen;
  }, [listen]);

  // Expose zero-delay simultaneous voice handle directly to ConversationPanel.
  useImperativeHandle(
    ref,
    () => ({
      unlock: unlockAudio,
      getMode: () => voiceModeRef.current,
      speakReply: (
        text: string,
        lang: Language,
        audioBase64?: string | null,
      ) => {
        if (!automaticRef.current || !text.trim() || document.hidden) return;
        // 1. If synchronized HD WAV arrived with text, play it on this exact frame!
        if (audioBase64) {
          void playHd(text, true, lang, audioBase64);
          return;
        }
        // 2. In Instant mode (default), speak on the EXACT same tick text appears (0ms gap!).
        if (voiceModeRef.current === "instant") {
          if (speakInstant(text, lang, true)) return;
        }
        // 3. Otherwise (HD fallback or browsers without speechSynthesis), fetch HD WAV.
        void playHd(text, true, lang);
      },
    }),
    [playHd, speakInstant, unlockAudio],
  );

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
      if (voiceModeRef.current === "instant") {
        speakInstant(last.text, language, false);
      } else {
        void playHd(last.text, false, language);
      }
    }
  }

  function toggleVoiceMode(next: VoiceMode) {
    unlockAudio();
    voiceModeRef.current = next;
    setVoiceMode(next);
    try {
      localStorage.setItem(VOICE_MODE_KEY, next);
    } catch {}
    notify(
      next === "instant"
        ? "Instant mode: text & voice fire simultaneously with zero delay."
        : "HD mode: text & Sam’s studio Gemini voice arrive together in one call.",
    );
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
      <audio ref={audioRef} playsInline preload="auto" className="hidden" />
      <div className="sam-aurora-border" aria-hidden />

      <div className="sam-inner">
        <div className="sam-console">
          <button
            type="button"
            className="sam-siri-orb"
            onClick={() => {
              unlockAudio();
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
              {voiceMode === "instant" ? "Instant Voice" : "HD Studio Voice"} ·{" "}
              {language}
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
                  void playHd(undefined, false, language);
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
                    void playHd(last.text, false, language);
                  }}
                >
                  <Volume2 size={15} />
                  <span>Replay HD</span>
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
              aria-checked={voiceMode === "instant"}
              onClick={() =>
                toggleVoiceMode(voiceMode === "instant" ? "hd" : "instant")
              }
              className="sam-toggle-pill"
              title="Instant: zero-delay simultaneous voice. HD: studio Gemini Achernar voice in one synced response."
            >
              {voiceMode === "instant" ? (
                <Zap size={13} />
              ) : (
                <Sparkles size={13} />
              )}
              <span>{voiceMode === "instant" ? "Instant" : "HD Voice"}</span>
            </button>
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
          Browser voice input may use a remote service. Instant mode speaks
          simultaneously with zero delay; switch to HD Voice for Gemini studio
          audio.
        </p>
        {notice && (
          <p role="status" className="sam-notice">
            {notice}
          </p>
        )}
      </div>
    </div>
  );
});
