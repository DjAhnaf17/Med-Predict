"use client";
import { useState, useEffect, type FormEvent, useRef } from "react";
import {
  ShieldCheck,
  Lock,
  FileDown,
  Video,
  X,
  Sparkles,
  Loader2,
  Send,
  ExternalLink,
  Ban,
  Mail,
} from "lucide-react";
import type { RxIntegrity } from "@/lib/rx-signing";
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
    _integrity?: RxIntegrity;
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
  visitId,
  refresh,
}: {
  note: RecordData["note"];
  path: string;
  visitId: string;
  refresh: () => Promise<void>;
}) {
  const [text, set] = useState(note?.text ?? ""),
    [old, show] = useState<RecordData["note"]>();
  const [busy, wait] = useState(false),
    [aiBusy, setAiBusy] = useState<"" | "brief" | "soap">(""),
    [error, fail] = useState(""),
    [brief, setBrief] = useState<{
      chiefComplaint: string;
      timelineHighlights: string[];
      allergyAlerts: string[];
      riskFlags: string[];
      suggestedQuestions: string[];
      differentialHints: string[];
    } | null>(null);
  async function runBrief() {
    try {
      setAiBusy("brief");
      fail("");
      const res = await fetch("/api/consult/ai-assist", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "brief", visitId }),
      });
      const json = await res.json();
      if (!res.ok) throw Error(json.error || "Could not generate brief.");
      setBrief(json.brief);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      setAiBusy("");
    }
  }
  async function draftSoap() {
    const seed =
      text.trim() ||
      brief?.chiefComplaint ||
      "Draft structured SOAP intake note from patient history.";
    try {
      setAiBusy("soap");
      fail("");
      const res = await fetch("/api/consult/ai-assist", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "soap", visitId, rawNotes: seed }),
      });
      const json = await res.json();
      if (!res.ok) throw Error(json.error || "Could not draft SOAP note.");
      const noteText = String(json.soap?.formattedNote ?? "").trim();
      const icd = Array.isArray(json.soap?.icd10Suggestions)
        ? json.soap.icd10Suggestions.join(", ")
        : "";
      set(
        [noteText, icd ? `\nICD-10 review hints: ${icd}` : ""]
          .filter(Boolean)
          .join("\n")
          .slice(0, 8000),
      );
      show(null);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      setAiBusy("");
    }
  }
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
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          className={light}
          disabled={!!aiBusy}
          onClick={runBrief}
        >
          {aiBusy === "brief" ? (
            <Loader2 size={14} className="animate-spin" />
          ) : (
            <Sparkles size={14} />
          )}
          AI Pre-Visit Brief
        </button>
        <button
          type="button"
          className={light}
          disabled={!!aiBusy}
          onClick={draftSoap}
        >
          {aiBusy === "soap" ? (
            <Loader2 size={14} className="animate-spin" />
          ) : (
            <Sparkles size={14} />
          )}
          Draft SOAP Note
        </button>
      </div>
      {brief && (
        <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3 text-xs space-y-2">
          <p className="font-bold text-blue-950">
            10-Second Pre-Visit Brief (AI Draft)
          </p>
          <p>
            <strong>Chief complaint:</strong> {brief.chiefComplaint}
          </p>
          {brief.allergyAlerts.length > 0 && (
            <p className="text-rose-800">
              <strong>Allergies:</strong> {brief.allergyAlerts.join(", ")}
            </p>
          )}
          {brief.timelineHighlights.length > 0 && (
            <ul className="list-disc pl-4 space-y-0.5">
              {brief.timelineHighlights.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          )}
          {brief.suggestedQuestions.length > 0 && (
            <div>
              <strong>Ask first:</strong>
              <ul className="list-disc pl-4 space-y-0.5">
                {brief.suggestedQuestions.map((q, i) => (
                  <li key={i}>{q}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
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
  visitId,
  path,
  refresh,
}: {
  rx: Rx | null;
  doctor: boolean;
  visitId: string;
  path: string;
  refresh: () => Promise<void>;
}) {
  const [rows, count] = useState(1),
    [busy, wait] = useState(false),
    [error, fail] = useState(""),
    [waPhone, setWaPhone] = useState(""),
    [waOpen, setWaOpen] = useState(false),
    [waResult, setWaResult] = useState<{
      notice: string;
      shareUrl: string;
      sent: boolean;
    } | null>(null),
    [emailOpen, setEmailOpen] = useState(false),
    [emailTo, setEmailTo] = useState(""),
    [emailResult, setEmailResult] = useState(""),
    [revokeStatus, setRevokeStatus] = useState("");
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
  async function sendWhatsApp() {
    if (!rx || !waPhone.trim()) return;
    try {
      wait(true);
      fail("");
      const res = await fetch("/api/prescriptions/whatsapp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ visitId, phone: waPhone.trim() }),
      });
      const json = await res.json();
      if (!res.ok) throw Error(json.error || "WhatsApp send failed.");
      setWaResult({
        notice: json.notice,
        shareUrl: json.shareUrl,
        sent: Boolean(json.sent),
      });
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  async function sendEmailPdf() {
    if (!rx) return;
    try {
      wait(true);
      fail("");
      setEmailResult("");
      const res = await fetch("/api/prescriptions/email", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ visitId, toEmail: emailTo.trim() }),
      });
      const json = await res.json();
      if (!res.ok) throw Error(json.error || "Could not email PDF.");
      setEmailResult(json.message || "Signed prescription PDF sent.");
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  async function revokeRx() {
    const reason = prompt(
      "Enter reason for revoking this prescription (min 3 chars):",
    );
    if (!reason || reason.trim().length < 3) return;
    try {
      wait(true);
      fail("");
      const res = await fetch("/api/prescriptions/revoke", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ visitId, reason: reason.trim() }),
      });
      const json = await res.json();
      if (!res.ok) throw Error(json.error || "Could not revoke prescription.");
      setRevokeStatus("Revoked · QR verification now shows REVOKED.");
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  if (rx) {
    const d = rx.document;
    const integrity = d._integrity;
    return (
      <section className="space-y-3 wrap-anywhere">
        <h3 className="font-semibold text-emerald-800 flex gap-2 items-center">
          <ShieldCheck size={18} />
          Approved · {date(rx.approvedAt)}
        </h3>
        <div className="rounded-lg bg-emerald-50 border border-emerald-200 px-3 py-2 text-xs text-emerald-900 space-y-0.5">
          <p className="font-semibold">
            {integrity?.serial ?? `MPX-${rx.code.slice(-8).toUpperCase()}`} ·{" "}
            {integrity ? "HMAC-SHA256 Signed" : "Legacy DB Reference"}
          </p>
          {integrity?.contentHash && (
            <p className="font-mono break-all text-[11px] opacity-85">
              SHA-256: {integrity.contentHash.slice(0, 28)}…
            </p>
          )}
        </div>
        {revokeStatus && (
          <p className="rounded-lg bg-rose-50 border border-rose-200 px-3 py-2 text-xs font-semibold text-rose-800">
            {revokeStatus}
          </p>
        )}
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
        <div className="flex flex-wrap gap-2">
          <button className={btn} disabled={busy} onClick={download}>
            <FileDown size={16} />
            PDF with QR
          </button>
          <a
            href={"/verify-prescription#" + rx.code}
            target="_blank"
            rel="noopener noreferrer"
            className={light}
          >
            <ExternalLink size={15} />
            Verify QR
          </a>
          <button
            type="button"
            className={light}
            disabled={busy}
            onClick={() => {
              setEmailOpen((v) => !v);
              setWaOpen(false);
            }}
          >
            <Mail size={15} />
            Email PDF
          </button>
          <button
            type="button"
            className={light}
            disabled={busy}
            onClick={() => {
              setWaOpen((v) => !v);
              setEmailOpen(false);
            }}
          >
            <Send size={15} />
            WhatsApp Alert
          </button>
          {doctor && !revokeStatus && (
            <button
              type="button"
              className="inline-flex items-center justify-center gap-1.5 rounded-xl min-h-11 px-3 text-sm font-semibold bg-rose-50 text-rose-700"
              disabled={busy}
              onClick={revokeRx}
            >
              <Ban size={15} />
              Revoke
            </button>
          )}
        </div>
        {emailOpen && (
          <div className="rounded-xl border border-blue-200 bg-blue-50/70 p-3 space-y-2 text-xs">
            <p className="font-semibold text-blue-950">
              Email signed prescription PDF (with QR code)
            </p>
            <p className="text-slate-600">
              Sent free via Med-Predict Gmail SMTP with the PDF attached. Leave blank to send to the patient&apos;s account email.
            </p>
            <div className="flex gap-2">
              <input
                type="email"
                value={emailTo}
                onChange={(e) => setEmailTo(e.target.value)}
                placeholder="Optional recipient email"
                className={field + " mt-0 flex-1"}
              />
              <button
                type="button"
                className={btn}
                disabled={busy}
                onClick={sendEmailPdf}
              >
                {busy ? "Sending…" : "Send PDF"}
              </button>
            </div>
            {emailResult && (
              <p className="font-semibold text-emerald-700">{emailResult}</p>
            )}
          </div>
        )}
        {waOpen && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-2 text-xs">
            <p className="font-semibold text-slate-800">
              Send privacy-safe verification link via WhatsApp
            </p>
            <p className="text-slate-600">
              Only the serial number and verification link are sent — never diagnoses or medicines.
            </p>
            <div className="flex gap-2">
              <input
                type="tel"
                value={waPhone}
                onChange={(e) => setWaPhone(e.target.value)}
                placeholder="+91 98765 43210"
                className={field + " mt-0 flex-1"}
              />
              <button
                type="button"
                className={btn}
                disabled={busy || waPhone.trim().length < 10}
                onClick={sendWhatsApp}
              >
                Send
              </button>
            </div>
            {waResult && (
              <div className="space-y-1.5 pt-1">
                <p
                  className={
                    waResult.sent
                      ? "font-semibold text-emerald-700"
                      : "text-amber-800"
                  }
                >
                  {waResult.notice}
                </p>
                <a
                  href={waResult.shareUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 font-semibold text-[#1246c8] underline"
                >
                  Open WhatsApp directly <ExternalLink size={12} />
                </a>
              </div>
            )}
          </div>
        )}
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
      className="consult-room m-auto bg-slate-50 rounded-xl w-[96vw] max-w-6xl max-h-[94dvh] text-slate-900 text-sm backdrop:bg-slate-950/50"
    >
      <header className="sticky top-0 z-10 bg-white border-b border-slate-200 p-4 flex items-center justify-between">
        <div>
          <p className="eyebrow">{live?"Video consultation":"Visit record"}</p>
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
          {doctor&&visit.report&&<details className="p-3 rounded-xl bg-blue-50 mb-4">
            <summary className="font-semibold">Shared symptom report</summary>
            <p className="mt-2">{visit.report.symptoms.join(", ")} · {visit.report.severity}</p>
            <p>{visit.report.notes}</p>
          </details>}
          {record ? (
            <>
              {doctor && (
                <div hidden={!notes}>
                  <Notes
                    note={record.note}
                    path={path}
                    visitId={visit.id}
                    refresh={refresh}
                  />
                </div>
              )}
              <div hidden={notes} className="space-y-3">
                <p className="text-xs text-amber-900 bg-amber-50 p-3 rounded-lg">
                  Demo only · Not valid for dispensing.
                </p>
                <Prescription
                  rx={record.prescription}
                  visitId={visit.id}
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
