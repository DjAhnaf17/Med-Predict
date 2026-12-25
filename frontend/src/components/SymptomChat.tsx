import { useEffect, useRef } from "react";
import { ArrowUp, Activity, RotateCcw } from "lucide-react";

export type ChatEntry = { speaker: "You" | "Assistant"; text: string };

interface Props {
  entries: ChatEntry[];
  draft: string;
  pending: string | null;
  busy: boolean;
  progress: string;
  onDraft: (text: string) => void;
  onSend: (text: string) => void;
  reset: () => void;
}

export function SymptomChat({entries, draft, pending, busy, progress, onDraft, onSend, reset}: Props) {
  const log = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
    if (entries.length && !busy) input.current?.focus({preventScroll: true});
  }, [entries, busy]);

  const replies = pending === "fever" ? ["Mild", "High", "Skip"] : pending ? ["Yes", "No"] : [];
  return (
    <>
      {entries.length === 0 ? (
        <div className="flex flex-col items-center gap-4 py-8 text-center sm:py-12">
          <div className="rounded-2xl bg-blue-50 p-3 text-[#1246c8]"><Activity size={28}/></div>
          <h2 className="text-2xl font-semibold tracking-tight text-[#0f2544]">What symptoms would you like to explore?</h2>
          <div className="flex flex-wrap justify-center gap-2">
            {["My head is pounding", "I have a cough and fever"].map(text =>
              <button key={text} type="button" onClick={() => {onDraft(text); input.current?.focus();}}
                className="rounded-full border border-slate-200 px-4 py-2 text-sm text-slate-600 hover:border-blue-300 hover:text-blue-700">{text}</button>)}
          </div>
        </div>
      ) : (
        <>
          <div className="flex items-center justify-between pb-4">
            <h2 className="font-semibold text-[#0f2544]">Symptom chat</h2>
            <button type="button" onClick={reset} className="flex items-center gap-1.5 text-sm text-slate-600 hover:text-blue-700">
              <RotateCcw size={14}/> Start over
            </button>
          </div>
          <div ref={log} role="log" aria-label="Messages" className="max-h-[44dvh] space-y-4 overflow-y-auto py-3 text-sm leading-relaxed">
            {entries.map(({speaker, text}, i) =>
              <div key={i} className={`w-fit max-w-[90%] whitespace-pre-wrap rounded-2xl px-4 py-3 wrap-anywhere ${speaker === "You"
                ? "ml-auto rounded-br-sm bg-[#1246c8] text-white" : "rounded-tl-sm bg-slate-50 text-[#0f2544]"}`}>
                <span className="sr-only">{speaker}: </span>{text}
              </div>)}
            {busy && <p className="text-sm text-blue-700">{progress}</p>}
            {!busy && !draft && replies.length > 0 && <div className="flex gap-2">
              {replies.map(text => <button type="button" key={text} onClick={() => onSend(text)}
                className="rounded-full border border-blue-200 px-4 py-2 font-medium text-[#1246c8] hover:bg-blue-50">{text}</button>)}
            </div>}
          </div>
        </>
      )}
      <div className="flex items-center gap-2 rounded-2xl border border-slate-300 p-2 shadow-sm focus-within:border-blue-500 focus-within:ring-2 focus-within:ring-blue-100">
        <textarea id="agent-message" aria-label="Message the symptom assistant" rows={2}
          ref={input} maxLength={600} value={draft} onChange={e => onDraft(e.target.value)}
          onKeyDown={e => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              if (draft.trim()) onSend(draft);
            }
          }}
          placeholder={entries.length ? "Add or correct a symptom…" : "Describe a fictional example…"}
          className="min-w-0 flex-1 resize-none p-2 text-base text-[#0f2544] outline-none"/>
        <button type="button" aria-label="Send message" disabled={!draft.trim()} onClick={() => onSend(draft)}
          className="rounded-full bg-[#1246c8] p-2.5 text-white hover:bg-blue-800 disabled:opacity-40">
          <ArrowUp size={19}/>
        </button>
      </div>
    </>
  );
}
