"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { AlertCircle, CalendarDays, CheckCircle2, Loader2, X } from "lucide-react";
import type { DemoDoctor } from "./DoctorsPanel";

export interface SavedDemoBooking {
  id: string;
  doctorId: string;
  doctorName: string;
  specialty: string;
  clinic: string;
  area: string;
  phone: string;
  scheduledFor: string;
  reason: string;
  status: string;
  createdAt: string;
}

export function BookSlotModal({
  doctor,
  onClose,
  onBooked,
}: {
  doctor: DemoDoctor;
  onClose: () => void;
  onBooked?: (booking: SavedDemoBooking) => void;
}) {
  const [date, setDate] = useState(() =>
    new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString().slice(0, 10)
  );
  const [time, setTime] = useState("10:30");
  const [reason, setReason] = useState(doctor.matched_disease ?? "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);

  const modal = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = modal.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setSaving(true);
    try {
      const iso = new Date(`${date}T${time}:00`).toISOString();
      const res = await fetch("/api/bookings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          doctorId: doctor.id,
          doctorName: doctor.name,
          specialty: doctor.specialty,
          clinic: doctor.clinic,
          area: doctor.area,
          phone: doctor.phone,
          scheduledFor: iso,
          reason: reason.trim(),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.error ?? "Could not book slot.");
        return;
      }
      setDone(true);
      onBooked?.(data.booking as SavedDemoBooking);
    } catch {
      setError("Network error. Please try again.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <dialog
      ref={modal}
      aria-labelledby="booking-title"
      onCancel={onClose}
      className="booking-modal m-auto max-h-[90dvh] w-[calc(100%-2rem)] max-w-md overflow-y-auto overscroll-contain rounded-2xl bg-transparent"
    >
      <div className="med-shell w-full rounded-2xl p-4 sm:p-6">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h3 id="booking-title" className="text-base font-bold text-[#0f2544]">
              Book Demo Appointment
            </h3>
            <p className="mt-0.5 text-xs font-medium text-[#1246c8]">
              {doctor.name} · {doctor.specialty}
            </p>
            <p className="text-[11px] text-[#5a6b84]">{doctor.area}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="flex size-11 shrink-0 items-center justify-center rounded-lg text-[#5a6b84] hover:bg-[#eff4ff]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {done ? (
          <div className="mt-6 space-y-4 text-center">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-[#e2f5ea] text-[#167e46]">
              <CheckCircle2 className="h-6 w-6" />
            </div>
            <div>
              <p className="text-sm font-bold text-[#0f2544]">
                Demo slot requested
              </p>
              <p className="mt-1 text-xs text-[#5a6b84]">
                Saved in your Appointments tab. An admin can approve or update
                its status.
              </p>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="inline-flex h-10 w-full items-center justify-center rounded-xl bg-[#1246c8] text-xs font-semibold text-white hover:bg-[#0e38a4]"
            >
              Done
            </button>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="mt-5 space-y-3.5">
            {error && (
              <div className="flex items-start gap-2 rounded-lg bg-[#fef1ee] px-3 py-2 text-xs text-[#a63421]">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Date
                </label>
                <input
                  type="date"
                  required
                  value={date}
                  onChange={(e) => setDate(e.target.value)}
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-xs focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Time
                </label>
                <input
                  type="time"
                  required
                  value={time}
                  onChange={(e) => setTime(e.target.value)}
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-xs focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                Reason for visit
              </label>
              <textarea
                rows={2}
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="Brief note about your symptoms"
                className="w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] p-3 text-xs focus:border-[#1246c8] focus:bg-white focus:outline-none"
              />
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={onClose}
                className="h-10 rounded-xl border border-[#dce5f7] px-4 text-xs font-semibold text-[#4a5d79] hover:bg-[#f5f7fc]"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={saving}
                className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-[#1246c8] px-5 text-xs font-semibold text-white hover:bg-[#0e38a4] disabled:opacity-60"
              >
                {saving ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <CalendarDays className="h-3.5 w-3.5" />
                )}
                <span>Confirm Slot</span>
              </button>
            </div>
          </form>
        )}
      </div>
    </dialog>
  );
}
