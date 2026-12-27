"use client";
import { useState, useEffect, type FormEvent, useRef } from "react";
import { ShieldCheck, Lock, FileDown, Video, X } from "lucide-react";
import type { Visit } from "./Appointments";
import VisitCall from "./VisitCall";
type Medicine = {
  name: string;
  dose: string;
  frequency: string;
  duration: string;
};
type Draft = {
  diagnosis: string;
  medications: Medicine[];
  instructions: string;
  followUp: string;
};
export type Rx = {
  code: string;
  approvedAt: string;
  document: Draft & {
    doctor: string;
    specialty: string | null;
    authority: string;
    registration: string;
    patient: string;
    date: string;
  };
};
type RecordData = {
  note?: { version: number; text: string; createdAt: string } | null;
  prescription: Rx | null;
};
const btn =
  "inline-flex items-center justify-center gap-2 rounded-xl min-h-11 px-3 text-sm font-semibold bg-[#1246c8] text-white disabled:opacity-50 focus-visible:ring-2";
const light =
  "inline-flex items-center justify-center gap-2 rounded-xl min-h-11 px-3 text-sm font-semibold bg-blue-50 text-blue-800";
const field =
  "block bg-white mt-1 w-full p-2 border min-h-11 rounded-lg border-slate-300 text-sm font-normal";
const date = (value: string) => new Date(value).toLocaleString();
async function api(path: string, body?: object) {
  const res = await fetch(path, {
    cache: "no-store",
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  const json = await res.json();
  if (!res.ok) throw Error(json.error || "Unable to load the visit.");
  return json as RecordData;
}
function Notes({
  note,
  path,
  refresh,
}: {
  note: RecordData["note"];
  path: string;
  refresh: () => Promise<void>;
}) {
  const [text, set] = useState(note?.text ?? ""),
    [old, show] = useState<RecordData["note"]>();
  const [busy, wait] = useState(false),
    [error, fail] = useState("");
  async function history(version: number) {
    if (!version) {
      show(null);
      return;
    }
    try {
      wait(true);
      show((await api(path + "&version=" + version)).note);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  async function save() {
    try {
      wait(true);
      fail("");
      await api(path, { action: "note", version: note?.version ?? 0, text });
      await refresh();
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return (
    <div className="space-y-3">
      <p className="flex gap-2 items-center font-semibold">
        <Lock size={16} />
        Private clinical notes
      </p>
      <p>Visible only to you. Each save adds a revision.</p>
      {note && (
        <label>
          Saved {date(note.createdAt)}
          <select
            className={field}
            disabled={busy}
            value={old?.version ?? 0}
            onChange={(e) => void history(+e.target.value)}
          >
            <option value={0}>Current · v{note.version}</option>
            {Array.from({ length: note.version - 1 }, (_, i) => (
              <option key={i} value={i + 1}>
                Version {i + 1}
              </option>
            ))}
          </select>
        </label>
      )}
      {old ? (
        <div className="whitespace-pre-wrap wrap-anywhere">
          {date(old.createdAt)}
          <br />
          {old.text}
        </div>
      ) : (
        <>
          <textarea
            className={field}
            aria-label="Clinical note"
            placeholder="Observations and follow-up plan"
            rows={9}
            maxLength={8000}
            disabled={busy}
            value={text}
            onChange={(e) => set(e.target.value)}
          />
          <button
            className={btn}
            disabled={busy || !text.trim() || text.trim() === note?.text}
            onClick={save}
          >
            Save revision
          </button>
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
function Prescription({
  rx,
  doctor,
  path,
  refresh,
}: {
  rx: Rx | null;
  doctor: boolean;
  path: string;
  refresh: () => Promise<void>;
}) {
  const [rows, count] = useState(1),
    [busy, wait] = useState(false),
    [error, fail] = useState("");
  async function approve(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget),
      value = (name: string) => String(f.get(name) ?? "");
    const draft: Draft = {
      diagnosis: value("diagnosis"),
      instructions: value("instructions"),
      followUp: value("followUp"),
      medications: Array.from({ length: rows }, (_, i) => ({
        name: value("name" + i),
        dose: value("dose" + i),
        frequency: value("frequency" + i),
        duration: value("duration" + i),
      })),
    };
    if (
      !confirm(
        "Approve this demo prescription and share it with the patient? The issued copy cannot be edited.",
      )
    )
      return;
    try {
      wait(true);
      fail("");
      await api(path, { action: "approve", approved: true, ...draft });
      await refresh();
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  async function download() {
    if (!rx) return;
    try {
      wait(true);
      fail("");
      await (await import("@/lib/prescription-pdf")).download(rx);
    } catch {
      fail("Could not prepare the PDF. Try again.");
    } finally {
      wait(false);
    }
  }
  if (rx) {
    const d = rx.document;
    return (
      <section className="space-y-3 wrap-anywhere">
        <h3 className="font-semibold text-emerald-800 flex gap-2">
          <ShieldCheck size={18} />
          Approved · {date(rx.approvedAt)}
        </h3>
        <p>
          {d.doctor} · {d.authority} · {d.registration}
        </p>
        <p>
          {d.patient} · {date(d.date)}
        </p>
        <strong>{d.diagnosis}</strong>
        {d.medications.map((m, i) => (
          <p key={i} className="p-3 rounded-xl bg-slate-50">
            <strong>{m.name}</strong>
            <br />
            {m.dose} · {m.frequency} · {m.duration}
          </p>
        ))}
        <p className="whitespace-pre-wrap">{d.instructions}</p>
        {d.followUp && <p>Follow-up · {d.followUp}</p>}
        <button className={btn} disabled={busy} onClick={download}>
          <FileDown size={18} />
          Download PDF with QR
        </button>
        {error && <p role="alert">{error}</p>}
      </section>
    );
  }
  if (!doctor)
    return (
      <div className="space-y-3">
        <p>No prescription has been issued for this visit.</p>
        <button
          className={light}
          onClick={() => void refresh().catch(() => fail("Refresh failed."))}
        >
          Check for updates
        </button>
        {error && <p role="alert">{error}</p>}
      </div>
    );
  return (
    <form onSubmit={approve}>
      <fieldset disabled={busy} className="space-y-3">
        <label className="block">
          Diagnosis
          <input name="diagnosis" required maxLength={500} className={field} />
        </label>
        {Array.from({ length: rows }, (_, i) => (
          <fieldset
            key={i}
            className="grid sm:grid-cols-2 gap-2 bg-slate-50 rounded-lg p-3"
          >
            <legend>Medication {i + 1}</legend>
            {[
              ["name", "Name"],
              ["dose", "Dose"],
              ["frequency", "Frequency"],
              ["duration", "Duration"],
            ].map(([name, label]) => (
              <label key={name}>
                {label}
                <input
                  className={field}
                  name={name + i}
                  required
                  maxLength={100}
                />
              </label>
            ))}
          </fieldset>
        ))}
        {rows < 8 && (
          <button
            type="button"
            className={light}
            onClick={() => count(rows + 1)}
          >
            Add medication
          </button>
        )}
        {rows > 1 && (
          <button
            type="button"
            className={light}
            onClick={() => count(rows - 1)}
          >
            Remove last
          </button>
        )}
        <label className="block">
          Instructions
          <textarea className={field} maxLength={1000} name="instructions" />
        </label>
        <label className="block">
          Follow-up date (optional)
          <input type="date" className={field} name="followUp" />
        </label>
        <label className="block">
          <input type="checkbox" required /> I reviewed the diagnosis,
          medications, doses and allergy history.
        </label>
        <button className={btn}>Approve and issue</button>
        {error && <p role="alert">{error}</p>}
      </fieldset>
    </form>
  );
}
function Workspace({
  visit,
  doctor,
  close,
}: {
  visit: Visit;
  doctor: boolean;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [record, set] = useState<RecordData>(),
    [error, fail] = useState(""),
    [notes, toggle] = useState(doctor);
  const path = "/api/consult?visit=" + encodeURIComponent(visit.id);
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    let active = true;
    api(path)
      .then((r) => {
        if (active) set(r);
      })
      .catch((e) => {
        if (active) fail(e.message);
      });
    return () => {
      active = false;
    };
  }, [path]);
  async function refresh() {
    set(await api(path));
  }
  const live = visit.status === "ACCEPTED";
  return (
    <dialog
      ref={dialog}
      onClose={close}
      aria-label="Consultation"
      className="m-auto bg-slate-50 rounded-xl w-[96vw] max-w-6xl max-h-[94dvh] text-slate-900 text-sm backdrop:bg-slate-950/50"
    >
      <header className="sticky top-0 z-10 bg-white border-b border-slate-200 p-4 flex items-center justify-between">
        <div>
          <h2 className="font-bold text-lg">
            {doctor ? visit.patient.fullName : visit.doctor.fullName}
          </h2>
          {date(visit.startsAt)} · {visit.duration} min
        </div>
        <button className={light} onClick={() => dialog.current?.close()}>
          <X size={16} />
          Close
        </button>
      </header>
      <div
        className={
          "grid gap-4 p-4 " +
          (live ? "lg:grid-cols-[1.7fr_1fr]" : "max-w-2xl mx-auto")
        }
      >
        {live && (
          <div>
            <VisitCall doctor={doctor} visitId={visit.id} />
            <p className="text-xs mt-2">
              Access opens 10 minutes before your visit and closes 15 minutes
              after the scheduled end.
            </p>
          </div>
        )}
        <section className="min-w-0 space-y-4 rounded-xl bg-white border border-slate-200 p-4">
          {doctor && (
            <div className="flex gap-2">
              <button
                className={notes ? btn : light}
                onClick={() => toggle(true)}
              >
                Notes
              </button>
              <button
                className={notes ? light : btn}
                onClick={() => toggle(false)}
              >
                Prescription
              </button>
            </div>
          )}
          {record ? (
            <>
              {doctor && (
                <div hidden={!notes}>
                  <Notes note={record.note} path={path} refresh={refresh} />
                </div>
              )}
              <div hidden={notes} className="space-y-3">
                <p className="text-xs text-amber-900 bg-amber-50 p-3 rounded-lg">
                  Demo only · Not valid for dispensing.
                </p>
                <Prescription
                  rx={record.prescription}
                  path={path}
                  doctor={doctor}
                  refresh={refresh}
                />
              </div>
            </>
          ) : (
            <p role="status">{error || "Loading visit…"}</p>
          )}
        </section>
      </div>
    </dialog>
  );
}
export default function Consultation({
  visit,
  doctor,
}: {
  visit: Visit;
  doctor: boolean;
}) {
  const [open, show] = useState(false);
  return (
    <>
      <button className={light + " ml-1"} onClick={() => show(true)}>
        <Video size={16} />
        {visit.status === "ACCEPTED" ? "Consultation" : "Visit records"}
      </button>
      {open && (
        <Workspace visit={visit} doctor={doctor} close={() => show(false)} />
      )}
    </>
  );
}
