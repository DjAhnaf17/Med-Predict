"use client";
import Image from "next/image";
import { useState, useEffect, useRef, type FormEvent } from "react";
import {
  BadgeCheck,
  Bell,
  CheckCheck,
  Lock,
  Send,
  CalendarDays,
  ShieldCheck,
  MessageSquare,
} from "lucide-react";

const card =
  "rounded-2xl bg-white border border-slate-200 p-4 sm:p-5 shadow-sm space-y-4 text-sm text-slate-900 min-w-0";
const field =
  "block border border-slate-300 rounded-xl min-h-11 px-3 mt-1 w-full min-w-0 bg-white text-sm font-normal";
const btn =
  "rounded-xl px-4 min-h-11 text-sm font-semibold bg-[#1246c8] text-white hover:bg-[#0f3aa6] disabled:opacity-50";
const secondary =
  "rounded-xl px-3 min-h-11 text-sm font-semibold text-[#1246c8] bg-[#eef2ff] hover:bg-blue-100";
const fmt = (date: string) =>
  new Date(date).toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
const clock = (date: string) =>
  new Date(date).toLocaleTimeString(undefined, {
    hour: "numeric",
    minute: "2-digit",
  });
async function call<T>(url: string, body?: object): Promise<T> {
  const response = await fetch("/api/" + url, {
    cache: "no-store",
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Please try again.");
  return result;
}
function useData<T>(path: string, interval = 0, body?: string) {
  const [data, set] = useState<T>();
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  const [tick, refresh] = useState(0);
  useEffect(() => {
    let active = true;
    let timer: number;
    async function load() {
      if (interval && document.hidden) {
        timer = window.setTimeout(load, interval);
        return;
      }
      try {
        const result = await call<T>(path, body ? JSON.parse(body) : undefined);
        if (active) {
          set(result);
          fail("");
        }
      } catch (e) {
        if (active) {
          set(undefined);
          fail((e as Error).message);
        }
      } finally {
        if (active && interval) timer = window.setTimeout(load, interval);
      }
    }
    void load();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [path, interval, tick, body]);
  async function submit(payload: object) {
    wait(true);
    try {
      await call(path, payload);
      refresh((t) => t + 1);
      return true;
    } catch (e) {
      fail((e as Error).message);
      return false;
    } finally {
      wait(false);
    }
  }
  const status = error ? (
    <p role="alert" className="rounded-xl bg-red-50 p-3 text-sm text-red-800">
      {error}{" "}
      <button
        type="button"
        onClick={() => refresh((t) => t + 1)}
        className="underline"
      >
        Refresh
      </button>
    </p>
  ) : data === undefined ? (
    <div
      role="status"
      className="h-12 animate-pulse rounded-xl bg-slate-100 p-3"
    >
      Loading…
    </div>
  ) : null;
  return { data, submit, busy, status, refresh: () => refresh((t) => t + 1) };
}
type Credential = {
  userId: string;
  registration: string;
  authority: string;
  evidence: string;
  status: string;
  updatedAt: string;
  user: { fullName: string; specialty: string };
};
export function CredentialForm() {
  const { data, status, busy, submit } = useData<Credential | null>(
    "credentials",
  );
  return (
    <section className={card}>
      <h3 className="flex gap-2 items-center text-lg font-semibold">
        <ShieldCheck />
        Professional credentials
      </h3>
      {status}
      {data && (
        <p className="bg-amber-50 text-amber-800 rounded-xl p-3">
          {data.authority} · {data.registration} · {data.status}
        </p>
      )}
      {data?.status === "PENDING" ? (
        <p>
          Awaiting administrator review. Refresh appointments after approval.
        </p>
      ) : data?.status === "VERIFIED" ? (
        <p>Refresh appointments to view your schedule.</p>
      ) : (
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault();
            void submit(Object.fromEntries(new FormData(e.currentTarget)));
          }}
        >
          <p>
            Verify your registration before receiving reports or consulting
            patients.
          </p>
          <div className="grid gap-3 sm:grid-cols-2">
            {[
              ["authority", "Licensing authority"],
              ["registration", "Registration number"],
              ["evidence", "Professional document reference"],
            ].map(([name, label]) => (
              <label key={name}>
                {label}
                <input
                  className={field}
                  name={name}
                  minLength={2}
                  maxLength={120}
                  required
                />
              </label>
            ))}
          </div>
          <p className="text-xs text-slate-600">
            Use the reference for evidence provided to the administrator
            separately. Keep private documents and passwords out of this form.
          </p>
          <button disabled={busy} className={btn}>
            Submit for review
          </button>
        </form>
      )}
    </section>
  );
}
export function CredentialQueue() {
  const { data, status, submit, busy, refresh } =
    useData<Credential[]>("credentials");
  return (
    <details className={card}>
      <summary className="cursor-pointer font-semibold">
        Doctor verification ·{" "}
        {data?.filter((d) => d.status === "PENDING").length ?? 0} pending
      </summary>
      {status}
      <button className={secondary} onClick={refresh}>
        Refresh queue
      </button>
      <p>
        Check the licensing register and professional documentation
        independently before approval.
      </p>
      {data?.map((d) => (
        <div
          key={d.userId}
          className="border-t border-slate-200 pt-3 space-y-2 wrap-anywhere"
        >
          <strong>
            {d.user.fullName} · {d.user.specialty}
          </strong>
          <p>
            {d.authority} · {d.registration} · {d.status}
          </p>
          <p>Evidence reference · {d.evidence}</p>
          {(d.status === "PENDING"
            ? ["VERIFIED", "REJECTED"]
            : d.status === "VERIFIED"
              ? ["REVOKED"]
              : []
          ).map((state, i) => (
            <button
              disabled={busy}
              className={i ? secondary : btn}
              key={state}
              onClick={() => {
                if (confirm("Confirm this credential decision?"))
                  void submit({
                    userId: d.userId,
                    version: d.updatedAt,
                    status: state,
                  });
              }}
            >
              {state === "VERIFIED"
                ? "Verify"
                : state === "REJECTED"
                  ? "Reject"
                  : "Revoke"}
            </button>
          ))}
        </div>
      ))}
    </details>
  );
}
type Slot = { id: string; startsAt: string; duration: number };
export function Availability() {
  const { data, status, submit, busy } = useData<Slot[]>("slots");
  const [error, fail] = useState("");
  async function save(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const d = new FormData(e.currentTarget);
    const stamp = (k: string) => +new Date(d.get("day") + "T" + d.get(k));
    const times: string[] = [],
      duration = Number(d.get("duration")),
      step = duration * 60000;
    const a = stamp("pause"),
      b = stamp("resume");
    if ((d.get("pause") || d.get("resume")) && !(a < b))
      return fail("Enter a valid break start and end.");
    for (let t = stamp("start"); t + step <= stamp("end"); t += step)
      if (!(t < b && t + step > a)) times.push(new Date(t).toISOString());
    if (!times.length)
      return fail("Select a time range with at least one complete slot.");
    fail("");
    await submit({ times, duration });
  }
  return (
    <details className={card}>
      <summary className="cursor-pointer font-semibold">
        <CalendarDays className="inline mr-2" size={18} />
        Availability · {data?.length ?? 0} open slots
      </summary>
      <form onSubmit={save} className="space-y-3">
        <p>
          Publish only the dates you work. Times use{" "}
          {Intl.DateTimeFormat().resolvedOptions().timeZone}.
        </p>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          {[
            ["day", "Date"],
            ["start", "From"],
            ["end", "Until"],
            ["pause", "Break starts"],
            ["resume", "Break ends"],
          ].map(([name, label], i) => (
            <label className="min-w-0" key={name}>
              {label}
              <input
                className={field}
                type={i ? "time" : "date"}
                step={i ? 900 : 1}
                required={i < 3}
                name={name}
              />
            </label>
          ))}
          <label>
            Length
            <select className={field} name="duration" defaultValue="30">
              {[15, 30, 45, 60].map((n) => (
                <option key={n} value={n}>
                  {n} min
                </option>
              ))}
            </select>
          </label>
        </div>
        <button className={btn} disabled={busy}>
          Publish slots
        </button>
      </form>
      {error && <p role="alert">{error}</p>}
      {status}
      <ul className="max-h-64 overflow-auto">
        {data?.map((s) => (
          <li
            className="flex justify-between items-center border-t border-slate-100 py-1"
            key={s.id}
          >
            {fmt(s.startsAt)} · {s.duration} min
            <button
              className={secondary}
              disabled={busy}
              onClick={() => void submit({ remove: s.id })}
            >
              Remove
            </button>
          </li>
        ))}
      </ul>
    </details>
  );
}
export function SlotPicker({
  clinician,
}: {
  clinician: { illustrated?:boolean; id: string; fullName: string; specialty: string | null };
}) {
  const [pickedDay,chooseDay]=useState("");
  const doctorId = clinician.id;
  const initials = clinician.fullName
    .replace(/^Dr\.?\s+/i, "")
    .split(/\s+/)
    .slice(0, 2)
    .map((n) => n[0])
    .join("")
    .toUpperCase();
  const { data, status } = useData<Slot[]>(
    "slots?doctorId=" + encodeURIComponent(doctorId),
  );
  const days = Map.groupBy(data ?? [], (s) =>
    new Date(s.startsAt).toLocaleDateString(undefined, {
      weekday: "short",
      month: "short",
      day: "numeric",
      year: "numeric",
    }),
  );
  return (
    <div className="space-y-3">
      <div className="flex gap-3 items-center rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        {clinician.illustrated?<Image src="/doctors/illustrated-physician.jpg" alt="AI illustration" width={56} height={56} className="rounded-full"/>:<span
          aria-hidden
          className="grid place-items-center size-14 shrink-0 rounded-full bg-[#eef2ff] text-[#1246c8] font-bold"
        >
          {initials}
        </span>}
        <div className="min-w-0 text-sm wrap-anywhere">
          <strong>{clinician.fullName}</strong>
          <p className="text-slate-600">{clinician.specialty}{clinician.illustrated&&" · AI illustration"}</p>
          <p className="mt-1 flex items-center gap-1 text-xs font-semibold text-emerald-800">
            <BadgeCheck size={16} />
            Verified doctor
          </p>
        </div>
      </div>
      <p className="text-xs text-slate-600">
        Available times · {Intl.DateTimeFormat().resolvedOptions().timeZone}
      </p>
      {status}
      {data?.length === 0 && (
        <p>No open times. Choose another doctor or check back later.</p>
      )}
      {days.size>1&&<div className="date-strip" role="group" aria-label="Available dates">
        {Array.from(days.keys(),day=><button key={day} type="button" aria-pressed={day===(days.has(pickedDay)?pickedDay:days.keys().next().value)} onClick={()=>chooseDay(day)}>{day}</button>)}
      </div>}
      <div className="max-h-72 overflow-auto space-y-4">
        {Array.from(days, ([day, slots]) => day===(days.has(pickedDay)?pickedDay:days.keys().next().value)&&(
          <fieldset className="p-1" key={day}>
            <legend className="text-sm font-semibold">{day}</legend>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2">
              {slots.map((s) => (
                <label key={s.id} className="cursor-pointer">
                  <input
                    className="sr-only peer"
                    type="radio"
                    name="startsAt"
                    data-slot={s.id}
                    data-minutes={s.duration}
                    value={s.startsAt}
                    required
                  />
                  <span className="grid text-center border border-blue-200 p-2 rounded-xl text-[#1246c8] text-sm font-semibold peer-checked:bg-[#1246c8] peer-checked:text-white peer-focus-visible:ring-2 ring-blue-400">
                    {clock(s.startsAt)}
                    <small>{s.duration} min</small>
                  </span>
                </label>
              ))}
            </div>
          </fieldset>
        ))}
      </div>
    </div>
  );
}

type Message = {
  id: string;
  mine: boolean;
  read: boolean;
  text: string;
  createdAt: string;
};
type Page = {
  messages: Message[];
  more: boolean;
  typing: boolean;
  open: boolean;
};
function Room({ id, close }: { id: string; close: () => void }) {
  const path = "messages?visit=" + encodeURIComponent(id);
  const { data, status, busy, submit } = useData<Page>(
    path,
    2500,
    '{"action":"read"}',
  );
  const [text, edit] = useState("");
  const [older, previous] = useState<Page>();
  const [error, fail] = useState("");
  const typing = useRef(0),
    nonce = useRef(""),
    dialog = useRef<HTMLDialogElement>(null),
    end = useRef<HTMLDivElement>(null);
  const latest = data?.messages.at(-1)?.id;
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  useEffect(() => {
    if (!older) end.current?.scrollIntoView({ block: "nearest" });
  }, [latest, older]);
  async function send(e: FormEvent) {
    e.preventDefault();
    if (!text.trim() || busy) return;
    nonce.current ||= crypto.randomUUID();
    if (await submit({ action: "send", text, clientId: nonce.current })) {
      edit("");
      nonce.current = "";
      previous(undefined);
    }
  }
  async function history() {
    try {
      const before = (older ?? data)?.messages[0]?.id;
      const page = await call<Page>(path, { action: "read", before });
      previous(page);
      fail("");
    } catch {
      fail("Unable to load history. Try again.");
    }
  }
  const page = older ?? data;
  return (
    <dialog
      ref={dialog}
      onClose={close}
      aria-label="Private appointment thread"
      className="m-auto w-screen max-w-none sm:max-w-lg sm:rounded-2xl backdrop:bg-slate-900/40"
    >
      <div className="flex flex-col h-dvh sm:h-[min(42rem,85dvh)] p-4 text-sm text-slate-900 bg-white">
        <header className="flex items-center justify-between">
          <h3 className="font-semibold text-lg">
            <Lock size={16} className="inline" /> Private thread
          </h3>
          <button className={secondary} onClick={() => dialog.current?.close()}>
            Close
          </button>
        </header>
        <p className="my-3 text-xs text-slate-600">
          Only for this appointment. Messages are not monitored for emergencies.
        </p>
        {status}
        {error && <p role="alert">{error}</p>}
        <div className="flex-1 overflow-auto space-y-3 py-2">
          {data && page?.more && (
            <button onClick={history} className={secondary}>
              Older messages
            </button>
          )}
          {data &&
            page?.messages.map((m) => (
              <div
                key={m.id}
                className={
                  "rounded-2xl p-3 w-fit max-w-[85%] whitespace-pre-wrap wrap-anywhere " +
                  (m.mine ? "ml-auto bg-[#1246c8] text-white" : "bg-slate-100")
                }
              >
                {m.text}
                <div className="mt-1 text-xs">
                  {fmt(m.createdAt)}
                  {m.mine && (m.read ? " · Read" : " · Sent")}
                </div>
              </div>
            ))}
          {data && !page?.messages.length && (
            <p>Ask about preparing for the visit.</p>
          )}
          <div ref={end} />
        </div>
        {older && (
          <button className={secondary} onClick={() => previous(undefined)}>
            Latest messages
          </button>
        )}
        <p role="status" className="text-xs h-6">
          {data?.typing ? "Typing…" : ""}
        </p>
        {data?.open ? (
          <form className="flex items-end gap-2" onSubmit={send}>
            <textarea
              aria-label="Message"
              className={field + " py-2"}
              maxLength={2000}
              rows={2}
              value={text}
              disabled={busy}
              placeholder="Write a message"
              onChange={(e) => {
                edit(e.target.value);
                nonce.current = "";
                if (Date.now() - typing.current > 3000) {
                  typing.current = Date.now();
                  void call(path, { action: "typing" }).catch(() => {});
                }
              }}
            />
            <button
              className={btn}
              disabled={busy || !text.trim()}
              aria-label="Send message"
            >
              <Send size={18} />
            </button>
          </form>
        ) : (
          data && <p>Thread closed</p>
        )}
      </div>
    </dialog>
  );
}
export function Thread({ id, count }: { id: string; count: number }) {
  const [open, toggle] = useState(false);
  return (
    <>
      <button className={secondary} onClick={() => toggle(true)}>
        <MessageSquare className="inline mr-2" size={16} />
        Messages{count > 0 && " · " + count + " unread"}
      </button>
      {open && <Room id={id} close={() => toggle(false)} />}
    </>
  );
}
type Inbox = {
  unread: number;
  threads: Record<string, number>;
  emailAlerts: boolean;
  items: {
    id: string;
    kind: string;
    createdAt: string;
    readAt: string | null;
    visitId: string | null;
  }[];
};
export function Alerts({
  go,
  counts,
}: {
  go: (id: string | null) => void;
  counts: (threads: Record<string, number>) => void;
}) {
  const { data, status, submit } = useData<Inbox>("notices", 15000);
  const [filter, change] = useState(false);
  const box = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (data) counts(data.threads);
  }, [data, counts]);
  const list = data?.items.filter((i) => !filter || !i.readAt);
  return (
    <>
      <button
        onClick={() => box.current?.showModal()}
        aria-label={"Notifications, " + (data?.unread ?? 0) + " unread"}
        className="relative flex items-center justify-center min-h-11 min-w-11 text-slate-700"
      >
        <Bell size={19} />
        {!!data?.unread && (
          <span className="absolute top-0 right-0 bg-[#1246c8] rounded-full text-white px-1.5 text-xs">
            {data.unread}
          </span>
        )}
      </button>
      <dialog
        ref={box}
        aria-label="Notifications"
        className="m-auto rounded-2xl w-[min(92vw,26rem)] backdrop:bg-slate-900/40"
      >
        <div className={card}>
          <div className="flex justify-between items-center">
            <h3 className="text-lg font-semibold">Notifications</h3>
            <button className={secondary} onClick={() => box.current?.close()}>
              Close
            </button>
          </div>
          {status}
          <div className="flex gap-2 flex-wrap">
            {["All", "Unread"].map((t, i) => (
              <button
                key={t}
                className={!!i === filter ? btn : secondary}
                onClick={() => change(!!i)}
              >
                {t}
              </button>
            ))}
            <button
              className="text-blue-800"
              onClick={() => void submit({ read: "all" })}
            >
              <CheckCheck className="inline" size={16} /> Mark all read
            </button>
          </div>
          <div className="overflow-auto max-h-80 space-y-1">
            {list?.map((i) => (
              <button
                key={i.id}
                onClick={() => {
                  void submit({ read: i.id });
                  box.current?.close();
                  go(i.visitId);
                }}
                className={
                  "block w-full text-left rounded-xl p-3 " +
                  (!i.readAt ? "bg-[#eef2ff] font-semibold" : "bg-white")
                }
              >
                {!i.readAt && (
                  <span className="mr-2 inline-block size-2 bg-[#1246c8] rounded-full" />
                )}
                {i.kind}
                <span className="block text-xs text-slate-600 mt-1">
                  {fmt(i.createdAt)}
                </span>
              </button>
            ))}
            {list?.length === 0 && <p>You’re all caught up.</p>}
          </div>
          {data && (
            <label className="flex gap-2 items-center">
              <input
                type="checkbox"
                checked={data.emailAlerts}
                onChange={(e) => void submit({ emailAlerts: e.target.checked })}
              />
              Allow generic account updates by email
            </label>
          )}
        </div>
      </dialog>
    </>
  );
}
