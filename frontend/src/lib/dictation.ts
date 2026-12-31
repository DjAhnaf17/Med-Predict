interface Recognition {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  start(): void;
  stop(): void;
  abort(): void;
  onresult: (event: {
    results: ArrayLike<ArrayLike<{ transcript: string }>>;
  }) => void;
  onerror: (event: { error: string }) => void;
  onend: () => void;
}

export type SpeechWindow = Window & {
  SpeechRecognition?: new () => Recognition;
  webkitSpeechRecognition?: new () => Recognition;
};

export function startDictation(
  Engine: new () => Recognition,
  locale: string,
  draft: string,
  signal: AbortSignal,
  update: (text: string) => void,
  done: (message: string) => void,
) {
  let mic: Recognition | undefined;
  let timer: ReturnType<typeof setTimeout>;
  let text = draft.trim();
  let finishing = false;
  let silentEnds = 0;
  let closed = false;

  function cancel() {
    closed = true;
    clearTimeout(timer);
    mic?.abort();
  }
  signal.addEventListener("abort", cancel, { once: true });

  function finish(
    message = text === draft.trim()
      ? "No speech detected. Try again or type below."
      : "Check the transcript before sending.",
  ) {
    if (closed) return;
    signal.removeEventListener("abort", cancel);
    cancel();
    done(message);
  }

  function begin() {
    if (closed || finishing) return;
    const prefix = text;
    try {
      const session = new Engine();
      mic = session;
      session.lang = locale;
      session.continuous = true;
      session.interimResults = true;
      session.onresult = ({ results }) => {
        if (closed || mic !== session) return;
        // Each event contains this session's full list. Interim words may be revised.
        const parts = Array.from(results, (result) =>
          result[0]?.transcript.trim(),
        );
        const next = [prefix, ...parts].filter(Boolean).join(" ");
        if (next.length > 600) {
          finish(
            "Message limit reached. Review your draft and send the rest separately.",
          );
          return;
        }
        text = next;
        update(text);
      };
      session.onerror = ({ error }) => {
        if (closed || mic !== session || error === "no-speech") return;
        if (finishing) return finish();
        finish(
          error === "not-allowed" || error === "service-not-allowed"
            ? "Allow microphone access or type below."
            : "Voice input stopped. Check your draft and try again.",
        );
      };
      session.onend = () => {
        if (closed || mic !== session) return;
        mic = undefined;
        if (finishing) return finish();
        // Some mobile browsers end recognition at a pause even in continuous mode.
        silentEnds = text === prefix ? silentEnds + 1 : 0;
        if (silentEnds >= 3) return finish();
        timer = setTimeout(begin, 200);
      };
      session.start();
    } catch {
      finish("Microphone unavailable. Check your draft or type below.");
    }
  }

  begin();
  return () => {
    if (closed || finishing) return;
    finishing = true;
    if (!mic) return finish();
    // Let the browser deliver the last final result before releasing the session.
    timer = setTimeout(() => finish(), 1500);
    try {
      mic.stop();
    } catch {
      finish();
    }
  };
}
