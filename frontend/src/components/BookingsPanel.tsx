"use client";

import { useEffect, useState } from "react";
import { CalendarDays, Loader2, MapPin, Phone } from "lucide-react";
import type { SavedDemoBooking } from "./BookSlotModal";

function formatDateTime(iso: string): string {
  return new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

const STATUS_STYLES: Record<string, string> = {
  PENDING: "bg-[#fde8c8] text-[#8f6007]",
  CONFIRMED: "bg-[#e2f5ea] text-[#167e46]",
  COMPLETED: "bg-[#eff4ff] text-[#1246c8]",
  CANCELLED: "bg-[#fef1ee] text-[#c23f28]",
};

export function BookingsPanel({
  onGoToDoctors,
}: {
  onGoToDoctors: () => void;
}) {
  const [bookings, setBookings] = useState<SavedDemoBooking[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    fetch("/api/bookings")
      .then((r) => r.json())
      .then((data) => {
        if (active && Array.isArray(data.bookings)) {
          setBookings(data.bookings);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center gap-2 py-14 text-xs text-[#5a6b84]">
        <Loader2 className="h-4 w-4 animate-spin text-[#1246c8]" />
        <span>Loading appointments…</span>
      </div>
    );
  }

  if (bookings.length === 0) {
    return (
      <section className="med-card-tint flex flex-col items-center justify-center rounded-2xl px-6 py-16 text-center">
        <div className="med-icon-ring flex h-14 w-14 items-center justify-center rounded-full">
          <CalendarDays className="h-6 w-6" />
        </div>
        <h2 className="mt-4 text-base font-bold text-[#0f2544]">
          No demo appointments yet
        </h2>
        <p className="mt-1 max-w-sm text-xs text-[#5a6b84]">
          Pick any specialist in the Doctors tab to request a demo consultation
          slot.
        </p>
        <button
          type="button"
          onClick={onGoToDoctors}
          className="mt-5 inline-flex h-10 items-center rounded-xl bg-[#1246c8] px-5 text-xs font-semibold text-white hover:bg-[#0e38a4]"
        >
          Browse Chennai Doctors
        </button>
      </section>
    );
  }

  return (
    <section className="space-y-3.5">
      <div className="flex items-center justify-between">
        <p className="text-xs text-[#5a6b84]">
          {bookings.length} booked demo slot{bookings.length === 1 ? "" : "s"}
        </p>
        <button
          type="button"
          onClick={onGoToDoctors}
          className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-[#1246c8] px-3.5 text-xs font-semibold text-white hover:bg-[#0e38a4]"
        >
          <CalendarDays className="h-3.5 w-3.5" />
          <span>Book Another</span>
        </button>
      </div>

      <div className="grid gap-3.5 md:grid-cols-2">
        {bookings.map((b) => (
          <article key={b.id} className="med-card-soft rounded-2xl p-5">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-[#0f2544]">
                  {b.doctorName}
                </h3>
                <p className="text-xs font-semibold text-[#1246c8]">
                  {b.specialty}
                </p>
              </div>
              <span
                className={`rounded-md px-2 py-0.5 text-[10px] font-bold uppercase ${
                  STATUS_STYLES[b.status] ?? "bg-[#eff4ff] text-[#1246c8]"
                }`}
              >
                {b.status}
              </span>
            </div>

            <div className="mt-3 space-y-1 text-xs text-[#4a5d79]">
              <p className="flex items-center gap-2 font-medium text-[#0f2544]">
                <CalendarDays className="h-3.5 w-3.5 text-[#1246c8]" />
                <span>{formatDateTime(b.scheduledFor)}</span>
              </p>
              <p className="flex items-center gap-2">
                <MapPin className="h-3.5 w-3.5 text-[#1246c8]" />
                <span>{b.area}</span>
              </p>
              <p className="flex items-center gap-2">
                <Phone className="h-3.5 w-3.5 text-[#1246c8]" />
                <span>{b.phone} (Demo)</span>
              </p>
              {b.reason && (
                <p className="pt-1 text-[11px] text-[#5a6b84]">
                  Note: {b.reason}
                </p>
              )}
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
