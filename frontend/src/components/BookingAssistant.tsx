"use client";
import { useEffect, useState, type FormEvent } from "react";
import { ReportPicker, type Clinician } from "./Appointments";
import { SlotPicker } from "./Care";
import type { SavedSymptomCheck } from "./SymptomCheckPanel";

type Review = {
  doctorId: string;
  startsAt: string;
  slotId: string;
  reportId: string | null;
  consent: boolean;
  minutes: string;
};
const primary =
  "rounded-xl bg-[#1246c8] text-white px-4 py-3 font-semibold disabled:opacity-50";
const link = "min-h-11 text-blue-700 font-medium underline";

export default function BookingAssistant({
  checks,
  openAppointments,
  onBusy,
}: {
  checks: SavedSymptomCheck[];
  openAppointments: () => void;
  onBusy: (busy: boolean) => void;
}) {
  const [doctors, list] = useState<Clinician[]>();
  const [doctorId, select] = useState("");
  const [version, reload] = useState(0);
  const [error, fail] = useState("");
  const [review, setReview] = useState<Review>();
  const [sent, complete] = useState(false);
  const [busy, setBusy] = useState(false);
  const doctor = doctors?.find((d) => d.id === doctorId);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const res = await fetch("/api/appointments?directory=1", {
          cache: "no-store",
          signal: controller.signal,
        });
        if (!res.ok) throw Error();
        const data = await res.json();
        if (!controller.signal.aborted) list(data.doctors);
      } catch {
        if (!controller.signal.aborted)
          fail("Unable to load doctors. Retry or sign in again.");
      }
    }
    load();
    return () => controller.abort();
  }, [version]);

  function refresh() {
    list(undefined);
    select("");
    fail("");
    setReview(undefined);
    reload((v) => v + 1);
  }
  function preview(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const slot = form.querySelector<HTMLInputElement>(
      'input[name="startsAt"]:checked',
    );
    if (!doctor || !slot?.dataset.slot || !slot.dataset.minutes) {
      fail("Choose an open time to continue.");
      return;
    }
    const data = new FormData(form);
    fail("");
    setReview({
      doctorId,
      slotId: slot.dataset.slot,
      minutes: slot.dataset.minutes,
      startsAt: slot.value,
      reportId: String(data.get("reportId") || "") || null,
      consent: data.has("consent"),
    });
  }
  async function submit() {
    if (!review || busy || sent) return;
    setBusy(true);
    onBusy(true);
    fail("");
    try {
      const { doctorId, startsAt, slotId, reportId, consent } = review;
      const response = await fetch("/api/appointments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doctorId, slotId, startsAt, reportId, consent }),
      });
      if (!response.ok) {
        fail(
          (await response.json()).error ||
            "Request unavailable. Refresh times.",
        );
        setReview(undefined);
        return;
      }
      complete(true);
    } catch {
      fail(
        "Could not verify the request. Check Appointments before trying again.",
      );
      setReview(undefined);
    } finally {
      setBusy(false);
      onBusy(false);
    }
  }
  const report = checks.find((c) => c.id === review?.reportId);
  return (
    <section
      aria-label="Appointment request"
      className="space-y-3 rounded-2xl border border-blue-100 bg-slate-50 p-4 text-sm text-slate-800"
    >
      <h3 className="text-base font-semibold">
        {sent
          ? "Request sent"
          : review
            ? "Review your request"
            : "Find a doctor"}
      </h3>
      {sent ? (
        <p role="status">
          Waiting for {doctor?.fullName} to accept. Your visit is pending.
        </p>
      ) : review ? (
        <div className="space-y-3">
          <strong>
            {doctor?.fullName} · {doctor?.specialty}
          </strong>
          <p>
            {new Date(review.startsAt).toLocaleString(undefined, {
              dateStyle: "full",
              timeStyle: "short",
            })}{" "}
            · {Intl.DateTimeFormat().resolvedOptions().timeZone} ·{" "}
            {review.minutes} min
          </p>
          <p className="wrap-anywhere">
            {report
              ? "Confirming immediately shares the report from " +
                new Date(report.createdAt).toLocaleString() +
                " (" +
                report.symptoms.join(", ") +
                "), including notes, severity and results."
              : "No report attached."}
          </p>
          <p>The doctor must accept your request.</p>
          <div className="flex flex-wrap gap-4">
            <button
              type="button"
              className={primary}
              disabled={busy || (!!review.reportId && !report)}
              onClick={submit}
            >
              {busy
                ? "Sending…"
                : report
                  ? "Confirm request and share report"
                  : "Confirm request"}
            </button>
            <button
              type="button"
              className={link}
              onClick={() => setReview(undefined)}
            >
              Change details
            </button>
          </div>
        </div>
      ) : !doctors ? (
        !error && <p role="status">Loading verified doctors…</p>
      ) : !doctors.length ? (
        <p>No verified doctors are listed yet. Please check back later.</p>
      ) : (
        <form onSubmit={preview} className="space-y-3">
          <label className="block">
            Verified doctor
            <select
              required
              value={doctorId}
              onChange={(e) => {
                select(e.target.value);
                fail("");
              }}
              className="mt-1 block w-full rounded-xl border border-slate-200 bg-white p-3"
            >
              <option value="">Choose a doctor</option>
              {doctors.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.fullName} · {d.specialty}
                </option>
              ))}
            </select>
          </label>
          {doctor && (
            <div key={doctor.id} className="space-y-3">
              <SlotPicker clinician={doctor} />
              <ReportPicker checks={checks} />
              <button type="submit" className={primary}>
                Review request
              </button>
            </div>
          )}
        </form>
      )}
      {error && (
        <p role="alert" className="text-red-800">
          {error}
        </p>
      )}
      <div className="flex flex-wrap justify-between gap-2">
        <button type="button" className={link} onClick={openAppointments}>
          View appointments
        </button>
        {!sent && !review && (
          <button type="button" className={link} onClick={refresh}>
            Refresh times
          </button>
        )}
      </div>
    </section>
  );
}
