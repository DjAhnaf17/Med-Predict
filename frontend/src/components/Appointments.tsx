"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import dynamic from "next/dynamic";
import { Availability, CredentialForm, SlotPicker, Thread } from "./Care";
import { CalendarDays, RefreshCw } from "lucide-react";
import type { SavedSymptomCheck } from "./SymptomCheckPanel";

const Consultation = dynamic(() => import("./Consultation"));
export type Clinician = {
  illustrated?: boolean;
  id: string;
  fullName: string;
  specialty: string | null;
};
export type Visit = {
  patientGroup?: string;
  id: string;
  startsAt: string;
  duration: number;
  patient: { fullName: string };
  doctor: Omit<Clinician, "id">;
  status: "PENDING" | "ACCEPTED" | "DECLINED" | "CANCELLED" | "COMPLETED";
  recommendation: string | null;
  report: Omit<SavedSymptomCheck, "id" | "emergencyReason"> | null;
};
type Schedule = {
  approved: boolean;
  appointments: Visit[];
  doctors: Clinician[];
};
const field =
  "mt-1 block w-full min-w-0 rounded-xl border border-slate-200 bg-white p-3 text-sm text-slate-900";
const primary =
  "rounded-xl bg-[#1246c8] px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50";
const secondary =
  "rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 hover:bg-slate-50";
const dateLabel = (s: string) =>
  new Date(s).toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });

export function ReportPicker({
  checks,
  required = false,
}: {
  checks: SavedSymptomCheck[];
  required?: boolean;
}) {
  const [selected, select] = useState("");
  if (!checks.length)
    return (
      <p className="text-sm text-slate-600">
        Run a symptom check to attach a report later.
      </p>
    );
  const report = checks.find((c) => c.id === selected);
  return (
    <>
      <label className="block text-sm font-medium">
        Symptom report{!required && " (optional)"}
        <select
          name="reportId"
          className={field}
          value={selected}
          required={required}
          onChange={(e) => select(e.target.value)}
        >
          <option value="">
            {required ? "Select a report" : "No attachment"}
          </option>
          {checks.map((c) => (
            <option key={c.id} value={c.id}>
              {dateLabel(c.createdAt)} · {c.symptoms.join(", ")}
            </option>
          ))}
        </select>
      </label>
      {report && (
        <div
          className="space-y-2 rounded-xl bg-blue-50 p-3 text-sm"
          key={report.id}
        >
          <p>
            {report.symptoms.join(", ")} · {report.severity}
          </p>
          {report.notes && <p className="wrap-anywhere">{report.notes}</p>}
          <label className="flex items-start gap-2">
            <input className="mt-1" type="checkbox" name="consent" required />
            Share this report, including notes, severity and model results, with
            the selected doctor now.
          </label>
        </div>
      )}
    </>
  );
}

export function Appointments({
  view,
  doctor = false,
  checks = [],
  counts = {},
  focusId,
}: {
  view?: "messages" | "prescriptions";
  counts?: Record<string, number>;
  focusId?: string | null;
  doctor?: boolean;
  checks?: SavedSymptomCheck[];
}) {
  const [filter, filterBy] = useState("");
  const [review, setReview] = useState<{
    summary: string;
    selection: string;
  }>();
  const [selected, pick] = useState("");
  const [schedule, setSchedule] = useState<Schedule>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [version, setVersion] = useState(0);
  const load = useCallback(async () => {
    try {
      const res = await fetch(
        view ? "/api/appointments?summary=1" : "/api/appointments",
        { cache: "no-store" },
      );
      if (!res.ok) throw Error();
      setSchedule(await res.json());
      setError("");
    } catch {
      setSchedule(undefined);
      setError("Could not load appointments. Refresh or sign in again.");
    }
  }, [view]);
  useEffect(() => {
    const refresh = () => {
      void load();
    };
    const start = window.setTimeout(refresh, 0);
    window.addEventListener("focus", refresh);
    return () => {
      window.clearTimeout(start);
      window.removeEventListener("focus", refresh);
    };
  }, [load]);

  useEffect(() => {
    if (schedule && focusId)
      document
        .getElementById("visit-" + focusId)
        ?.scrollIntoView({ block: "center" });
  }, [schedule, focusId]);
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (busy) return;
    const data = new FormData(e.currentTarget);
    const id = data.get("id");
    const action = data.get("action");
    const reportId = data.get("reportId") || null;
    const consent = data.has("consent");
    let payload;
    if (!id) {
      if (!data.get("startsAt")) {
        setError("Select an available time.");
        return;
      }
      const slot = e.currentTarget.querySelector<HTMLInputElement>(
        'input[name="startsAt"]:checked',
      );
      if (!slot?.dataset.slot) return;
      payload = {
        doctorId: data.get("doctorId"),
        slotId: slot.dataset.slot,
        startsAt: slot.value,
        reportId,
        consent,
      };
      const summary = [
        clinician?.fullName,
        dateLabel(slot.value),
        Intl.DateTimeFormat().resolvedOptions().timeZone,
        slot.dataset.minutes + " min",
        reportId ? "Share report and notes with this doctor" : "No report",
      ].join(" · ");
      const selection = JSON.stringify(payload);
      if (review?.summary !== summary || review.selection !== selection) {
        setReview({ summary, selection });
        return;
      }
      setReview(undefined);
    } else {
      payload = {
        id,
        action,
        reportId,
        consent,
        recommendation: data.get("recommendation"),
      };
    }
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const res = await fetch("/api/appointments", {
        method: id ? "PATCH" : "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await res.json();
      if (!res.ok) {
        setError(json.error || "Could not update this request.");
        return;
      }
      setNotice(
        !id
          ? "Request sent. Wait for the doctor to accept."
          : action === "recommend"
            ? "Recommendation sent to the patient."
            : "Appointment updated.",
      );
      if (!id) {
        setVersion((n) => n + 1);
        pick("");
      }
      await load();
    } catch {
      setError("Connection interrupted. Refresh before trying again.");
    } finally {
      setBusy(false);
    }
  }

  function actionForm(id: string, action: string, label: string, main = false) {
    return (
      <form onSubmit={submit}>
        <input type="hidden" name="id" value={id} />
        <input type="hidden" name="action" value={action} />
        <button className={main ? primary : secondary}>{label}</button>
      </form>
    );
  }
  const clinician = schedule?.doctors.find((d) => d.id === selected);
  const visits = [...(schedule?.appointments ?? [])].sort((a, b) => {
    const rank = (v: Visit) =>
      v.status === "PENDING" || v.status === "ACCEPTED" ? 0 : 1;
    return (
      rank(a) - rank(b) ||
      (rank(a) ? -1 : 1) * a.startsAt.localeCompare(b.startsAt)
    );
  });
  if (view) {
    const available = visits.filter(
      (v) => v.status === "ACCEPTED" || v.status === "COMPLETED",
    );
    return (
      <section className="space-y-4">
        {error ? (
          <p role="alert">{error}</p>
        ) : !schedule ? (
          <p role="status">Loading visits…</p>
        ) : !available.length ? (
          <p className="surface p-6">
            Accepted and completed visits will appear here.
          </p>
        ) : (
          available.map((v) => (
            <article key={v.id} className="surface p-5 space-y-3">
              <h2 className="font-bold">
                {doctor ? v.patient.fullName : v.doctor.fullName}
              </h2>
              <p className="text-sm">
                {dateLabel(v.startsAt)} · {v.status.toLowerCase()}
              </p>
              {view === "messages" ? (
                <Thread id={v.id} count={counts[v.id] ?? 0} />
              ) : (
                <>
                  <p className="text-sm">
                    Open the consultation to check for a prescription.
                  </p>
                  <Consultation visit={v} doctor={doctor} />
                </>
              )}
            </article>
          ))
        )}
      </section>
    );
  }
  return (
    <fieldset disabled={busy} className="min-w-0 space-y-5 text-[#0f2544]">
      <div className="flex items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-lg font-bold">
          <CalendarDays size={20} className="text-blue-700" />
          {doctor ? "Patient requests" : "My appointments"}
        </h2>
        <button
          className="flex items-center gap-1.5 text-sm font-medium text-blue-700"
          onClick={() => {
            setNotice("");
            void load();
          }}
        >
          <RefreshCw size={15} /> Refresh
        </button>
      </div>
      {doctor &&
        schedule &&
        (schedule.approved ? (
          <details className="surface p-4">
            <summary className="font-semibold">
              Manage availability · Verified doctor
            </summary>
            <Availability />
          </details>
        ) : (
          <CredentialForm />
        ))}
      {doctor && schedule?.approved && (
        <p className="text-sm text-slate-600">
          Accepting a request declines any other pending requests for the same
          time. Times use your local time zone.
        </p>
      )}
      {error && (
        <p
          role="alert"
          className="rounded-xl bg-red-50 p-3 text-sm text-red-800"
        >
          {error}
        </p>
      )}
      {notice && (
        <p
          role="status"
          className="rounded-xl bg-emerald-50 p-3 text-sm text-emerald-800"
        >
          {notice}
        </p>
      )}
      {!schedule && !error && <p>Loading appointments…</p>}
      {schedule && !doctor && (
        <section className="med-card-soft rounded-2xl p-5">
          {schedule.doctors.length ? (
            <form
              key={version}
              onChange={() => setReview(undefined)}
              onClick={(e) => {
                if ((e.target as HTMLElement).closest(".date-strip"))
                  setReview(undefined);
              }}
              onSubmit={submit}
              className="space-y-4"
            >
              <label className="block text-sm font-semibold">
                Choose a doctor
                <select
                  onChange={(e) => pick(e.target.value)}
                  name="doctorId"
                  required
                  className={field}
                  value={clinician?.id ?? ""}
                >
                  <option value="">Select an approved doctor</option>
                  {schedule.doctors.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.fullName} · {d.specialty}
                    </option>
                  ))}
                </select>
              </label>
              {clinician && <SlotPicker key={selected} clinician={clinician} />}
              <ReportPicker key={selected} checks={checks} />
              {review && (
                <p className="rounded-xl p-4 text-sm bg-blue-50" role="status">
                  {review.summary}
                </p>
              )}
              <button
                disabled={!clinician}
                className={primary + " min-h-11 w-full sm:w-auto"}
              >
                {review ? "Confirm request" : "Review appointment"}
              </button>
            </form>
          ) : (
            <p className="text-sm">
              No doctor accounts are available for booking yet. Demo profiles
              cannot receive reports.
            </p>
          )}
        </section>
      )}
      {schedule?.approved && !visits.length && (
        <p className="py-6 text-center text-sm text-slate-500">
          No appointments yet.
        </p>
      )}
      {visits.length > 0 && (
        <div
          className="flex flex-wrap items-center gap-2"
          role="group"
          aria-label="Filter visits"
        >
          {[
            "",
            "PENDING",
            "ACCEPTED",
            "COMPLETED",
            "DECLINED",
            "CANCELLED",
          ].map((status) => (
            <button
              key={status}
              className="rounded-xl px-3 min-h-11 text-sm font-semibold capitalize aria-pressed:bg-blue-700 aria-pressed:text-white"
              aria-pressed={filter === status}
              onClick={() => filterBy(status)}
            >
              {status.toLowerCase() || "All"} ·{" "}
              {visits.filter((v) => !status || v.status === status).length}
            </button>
          ))}
        </div>
      )}
      {visits
        .filter((v) => !filter || v.status === filter)
        .map((v) => {
          const active = v.status === "PENDING" || v.status === "ACCEPTED";
          return (
            <article
              data-visit={v.status}
              id={"visit-" + v.id}
              key={v.id}
              className="med-card-soft space-y-4 rounded-2xl p-5"
            >
              <header className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h3 className="font-bold">
                    {doctor ? v.patient.fullName : v.doctor.fullName}
                  </h3>
                  <p className="mt-1 text-sm text-slate-600">
                    <strong>{dateLabel(v.startsAt)}</strong> · {v.duration} min
                    · {Intl.DateTimeFormat().resolvedOptions().timeZone}
                  </p>
                </div>
                <span className="rounded-full bg-blue-50 px-3 py-1 text-xs font-semibold capitalize text-blue-800">
                  {v.status.toLowerCase()}
                </span>
              </header>
              {["ACCEPTED", "COMPLETED"].includes(v.status) && (
                <Thread id={v.id} count={counts[v.id] ?? 0} />
              )}
              {["ACCEPTED", "COMPLETED"].includes(v.status) && (
                <Consultation visit={v} doctor={doctor} />
              )}
              {v.report && (
                <details className="space-y-2 rounded-xl bg-slate-50 p-3 text-sm wrap-anywhere">
                  <summary className="cursor-pointer font-semibold">
                    Shared report · {dateLabel(v.report.createdAt)}
                  </summary>
                  <p>
                    {v.report.symptoms.join(", ")} · {v.report.severity}
                  </p>
                  {v.report.notes && <p>{v.report.notes}</p>}
                  <p className="text-xs text-slate-600">
                    Model output only · {v.report.topCondition}
                  </p>
                  {v.report.predictions.map((p) => (
                    <p key={p.disease}>
                      {p.disease} · {(100 * p.probability).toFixed(1)}%
                    </p>
                  ))}
                </details>
              )}
              {doctor && active && !v.report && (
                <p className="text-sm text-slate-500">No report shared.</p>
              )}
              {doctor && v.status === "PENDING" && (
                <div className="flex gap-2">
                  {actionForm(v.id, "accept", "Accept", true)}
                  {actionForm(v.id, "decline", "Decline")}
                </div>
              )}
              {doctor && v.status === "ACCEPTED" && (
                <form onSubmit={submit} className="space-y-3">
                  <input type="hidden" name="id" value={v.id} />
                  <input type="hidden" name="action" value="recommend" />
                  <label className="block text-sm font-semibold">
                    Recommendation for {v.patient.fullName}
                    <textarea
                      name="recommendation"
                      required
                      maxLength={4000}
                      rows={4}
                      className={field}
                    />
                  </label>
                  <button className={primary}>
                    Send and complete appointment
                  </button>
                </form>
              )}
              {v.recommendation && (
                <div className="rounded-xl bg-emerald-50 p-4 text-sm">
                  <strong>Recommendation from {v.doctor.fullName}</strong>
                  <p className="mt-2 whitespace-pre-wrap wrap-anywhere">
                    {v.recommendation}
                  </p>
                </div>
              )}
              {!doctor && active && !v.report && checks.length > 0 && (
                <details>
                  <summary className="cursor-pointer text-sm font-semibold text-blue-700">
                    Attach a symptom report
                  </summary>
                  <form onSubmit={submit} className="mt-3 space-y-3">
                    <input type="hidden" name="id" value={v.id} />
                    <input type="hidden" name="action" value="share" />
                    <ReportPicker required checks={checks} />
                    <button className={primary}>Share report</button>
                  </form>
                </details>
              )}
              {!doctor &&
                active &&
                actionForm(v.id, "cancel", "Cancel appointment")}
            </article>
          );
        })}
    </fieldset>
  );
}
