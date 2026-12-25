"use client";

import dynamic from "next/dynamic";
import { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  CalendarDays,
  Clock,
  ExternalLink,
  Info,
  LayoutGrid,
  Loader2,
  Map as MapIcon,
  MapPin,
  Phone,
  Search,
  Star,
} from "lucide-react";
import { BookSlotModal } from "./BookSlotModal";
import { MotionReveal } from "./motion/MotionReveal";

const ChennaiMap = dynamic(
  () => import("./ChennaiMap").then((m) => m.ChennaiMap),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-[440px] items-center justify-center rounded-2xl border border-[#dce5f7] bg-[#f7f9fe] text-xs text-[#5a6b84]">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1246c8]" />
        Loading interactive Chennai map…
      </div>
    ),
  }
);

export interface DemoDoctor {
  id: string;
  name: string;
  specialty: string;
  qualification: string;
  experience_years: number;
  clinic: string;
  area: string;
  phone: string;
  timings: string;
  rating: number;
  lat: number;
  lng: number;
  photo: string;
  map_url: string;
  is_demo: boolean;
  matched_disease?: string;
  conditions_covered?: string[];
}

export function DoctorAvatar({
  src,
  name,
  size = "lg",
}: {
  src: string;
  name: string;
  size?: "sm" | "lg";
}) {
  const [failed, setFailed] = useState(false);
  const initials = name
    .replace(/^Dr\.\s*/i, "")
    .split(/\s+/)
    .slice(0, 2)
    .map((p) => p[0] ?? "")
    .join("")
    .toUpperCase();

  const boxClass = size === "sm" ? "h-12 w-12" : "h-16 w-16";

  if (failed || !src) {
    return (
      <div
        className={`${boxClass} flex shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-[#2b63e8] to-[#1246c8] text-sm font-bold text-white ring-2 ring-[#dce7fb]`}
        aria-label={name}
      >
        {initials || "DR"}
      </div>
    );
  }

  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={src}
      alt={name}
      onError={() => setFailed(true)}
      className={`${boxClass} shrink-0 rounded-full object-cover object-top ring-2 ring-[#dce7fb]`}
    />
  );
}

export function DoctorsPanel({readOnly = false}: {readOnly?: boolean}) {
  const [doctors, setDoctors] = useState<DemoDoctor[]>([]);
  const [notice, setNotice] = useState(
    "Demo specialist profiles and phone numbers are fictional entries for academic showcase only."
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [selectedSpecialty, setSelectedSpecialty] = useState("All");
  const [viewMode, setViewMode] = useState<"grid" | "map">("grid");
  const [bookingDoctor, setBookingDoctor] = useState<DemoDoctor | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const res = await fetch("/api/doctors");
        const data = await res.json().catch(() => ({}));
        if (!active) return;
        if (!res.ok) {
          setError(data.error ?? "Failed to load specialists.");
        } else {
          setDoctors(Array.isArray(data.doctors) ? data.doctors : []);
          if (data.notice) setNotice(data.notice);
        }
      } catch {
        if (active) {
          setError("Backend server is offline. Start FastAPI on port 8000.");
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const specialties = useMemo(() => {
    const unique = Array.from(new Set(doctors.map((d) => d.specialty)));
    return ["All", ...unique];
  }, [doctors]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return doctors.filter((doc) => {
      const matchesSpec =
        selectedSpecialty === "All" || doc.specialty === selectedSpecialty;
      if (!matchesSpec) return false;
      if (!q) return true;
      return (
        doc.name.toLowerCase().includes(q) ||
        doc.specialty.toLowerCase().includes(q) ||
        doc.area.toLowerCase().includes(q) ||
        (doc.conditions_covered ?? []).some((c) => c.toLowerCase().includes(q))
      );
    });
  }, [doctors, query, selectedSpecialty]);

  return (
    <section className="space-y-4">
      <div className="flex items-start gap-2.5 rounded-2xl border border-[#cfe0fb] bg-[#eff4ff] px-4 py-3 text-xs text-[#234375]">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#1246c8]" />
        <p>
          <strong className="font-semibold text-[#1246c8]">
            Chennai Demo Directory:
          </strong>{" "}
          {notice} Switch to Map view to explore locations across Chennai.
        </p>
      </div>

      {/* Search, Filter & Grid/Map Switch */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative w-full sm:max-w-sm">
          <Search
            className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[#7386a3]"
            aria-hidden="true"
          />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search specialist, area, or condition…"
            className="h-10 w-full rounded-xl border border-[#dce5f7] bg-white pr-4 pl-10 text-xs text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedSpecialty}
            onChange={(e) => setSelectedSpecialty(e.target.value)}
            aria-label="Filter by specialty"
            className="h-10 rounded-xl border border-[#dce5f7] bg-white px-3 text-xs font-medium text-[#0f2544] focus:border-[#1246c8] focus:outline-none"
          >
            {specialties.map((spec) => (
              <option key={spec} value={spec}>
                {spec}
              </option>
            ))}
          </select>

          <div className="inline-flex rounded-xl border border-[#dce5f7] bg-[#f4f7fd] p-1">
            <button
              type="button"
              onClick={() => setViewMode("grid")}
              className={`inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-semibold transition ${
                viewMode === "grid"
                  ? "bg-[#1246c8] text-white"
                  : "text-[#4a5d79] hover:text-[#1246c8]"
              }`}
            >
              <LayoutGrid className="h-3.5 w-3.5" />
              <span>Cards</span>
            </button>
            <button
              type="button"
              onClick={() => setViewMode("map")}
              className={`inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-semibold transition ${
                viewMode === "map"
                  ? "bg-[#1246c8] text-white"
                  : "text-[#4a5d79] hover:text-[#1246c8]"
              }`}
            >
              <MapIcon className="h-3.5 w-3.5" />
              <span>Map</span>
            </button>
          </div>
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center gap-2 py-14 text-xs text-[#5a6b84]">
          <Loader2 className="h-4 w-4 animate-spin text-[#1246c8]" />
          <span>Loading Chennai specialists…</span>
        </div>
      ) : error ? (
        <div className="flex items-start gap-2 rounded-2xl border border-[#f2b5a8] bg-[#fef1ee] p-4 text-xs text-[#a63421]">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      ) : viewMode === "map" ? (
        <ChennaiMap doctors={filtered} />
      ) : filtered.length === 0 ? (
        <p className="py-12 text-center text-xs text-[#6c7d96]">
          No matching specialists found.
        </p>
      ) : (
        <MotionReveal
          staggerSelector=".doctor-card"
          y={12}
          duration={0.45}
          scroll
          className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3"
        >
          {filtered.map((doc) => (
            <article
              key={doc.id}
              className="doctor-card med-card-soft med-hover-lift flex flex-col justify-between gap-4 rounded-2xl p-5 hover:border-[#bfd2f7]"
            >
              <div>
                <div className="flex items-start gap-3.5">
                  <DoctorAvatar src={doc.photo} name={doc.name} size="lg" />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="truncate text-sm font-bold text-[#0f2544]">
                        {doc.name}
                      </h3>
                      <span className="shrink-0 rounded bg-[#fde8c8] px-1.5 py-0.5 text-[9.5px] font-bold uppercase text-[#8f6007]">
                        Demo
                      </span>
                    </div>
                    <p className="mt-0.5 text-xs font-semibold text-[#1246c8]">
                      {doc.specialty}
                    </p>
                    <p className="mt-0.5 text-[11px] text-[#5a6b84]">
                      {doc.qualification}
                    </p>
                    <div className="mt-1.5 flex items-center gap-2.5 text-[11px] text-[#4a5d79]">
                      <span className="inline-flex items-center gap-1 font-semibold text-[#0f2544]">
                        <Star className="h-3 w-3 fill-[#f2b73b] text-[#f2b73b]" />
                        {doc.rating.toFixed(1)}
                      </span>
                      <span>·</span>
                      <span>{doc.experience_years} yrs exp</span>
                    </div>
                  </div>
                </div>

                <div className="mt-4 space-y-1.5 text-[11.5px] text-[#4a5d79]">
                  <p className="flex items-center gap-2">
                    <MapPin className="h-3.5 w-3.5 shrink-0 text-[#1246c8]" />
                    <span className="truncate">{doc.area}</span>
                  </p>
                  <p className="flex items-center gap-2">
                    <Clock className="h-3.5 w-3.5 shrink-0 text-[#1246c8]" />
                    <span>{doc.timings}</span>
                  </p>
                  <p className="flex items-center gap-2 font-medium text-[#0f2544]">
                    <Phone className="h-3.5 w-3.5 shrink-0 text-[#1246c8]" />
                    <span>{doc.phone}</span>
                  </p>
                </div>

                {doc.conditions_covered && doc.conditions_covered.length > 0 && (
                  <div className="mt-3.5 flex flex-wrap gap-1.5">
                    {doc.conditions_covered.slice(0, 3).map((cond) => (
                      <span
                        key={cond}
                        className="rounded-md bg-[#eff4ff] px-2 py-0.5 text-[10px] font-medium text-[#2c4f94]"
                      >
                        {cond}
                      </span>
                    ))}
                    {doc.conditions_covered.length > 3 && (
                      <span className="rounded-md bg-[#edf2fc] px-2 py-0.5 text-[10px] font-medium text-[#5a6b84]">
                        +{doc.conditions_covered.length - 3} more
                      </span>
                    )}
                  </div>
                )}
              </div>

              <div className={readOnly ? "grid grid-cols-2 gap-2 pt-1" : "grid grid-cols-3 gap-2 pt-1"}>
                {!readOnly && <button
                  type="button"
                  onClick={() => setBookingDoctor(doc)}
                  className="inline-flex h-9 items-center justify-center gap-1 rounded-lg bg-[#1246c8] px-2 text-[11px] font-semibold text-white transition hover:bg-[#0e38a4]"
                >
                  <CalendarDays className="h-3.5 w-3.5 shrink-0" />
                  <span>Book</span>
                </button>}
                <a
                  href={`tel:${doc.phone.replace(/\s+/g, "")}`}
                  className="inline-flex h-9 items-center justify-center gap-1 rounded-lg border border-[#1246c8]/50 bg-white px-2 text-[11px] font-semibold text-[#1246c8] transition hover:bg-[#eff4ff]"
                >
                  <Phone className="h-3.5 w-3.5 shrink-0" />
                  <span>Call</span>
                </a>
                <a
                  href={doc.map_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex h-9 items-center justify-center gap-1 rounded-lg border border-[#dce5f7] bg-white px-2 text-[11px] font-semibold text-[#3d4f69] transition hover:border-[#1246c8]/40 hover:text-[#1246c8]"
                >
                  <MapPin className="h-3.5 w-3.5 shrink-0" />
                  <span>Map</span>
                  <ExternalLink className="h-2.5 w-2.5 opacity-70" />
                </a>
              </div>
            </article>
          ))}
        </MotionReveal>
      )}

      {bookingDoctor && (
        <BookSlotModal
          doctor={bookingDoctor}
          onClose={() => setBookingDoctor(null)}
        />
      )}
    </section>
  );
}
