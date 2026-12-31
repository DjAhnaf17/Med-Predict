"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  ArrowRightLeft,
  CalendarClock,
  CheckCircle2,
  Loader2,
  Plus,
  Search,
  ShieldAlert,
  ShieldCheck,
  Stethoscope,
  X,
} from "lucide-react";

interface DoctorRow {
  id: string;
  email: string;
  fullName: string;
  specialty: string;
  emailVerifiedAt: string | null;
  createdAt: string;
  upcomingSlots: number;
  stats: {
    pendingVisits: number;
    acceptedVisits: number;
    completedVisits: number;
    issuedRx: number;
    revokedRx: number;
  };
  credential: {
    registration: string;
    authority: string;
    evidence: string;
    status: string;
    reviewedBy: string | null;
    updatedAt: string;
  } | null;
}

interface SchedulePayload {
  slots: { id: string; startsAt: string; duration: number }[];
  appointments: {
    id: string;
    startsAt: string;
    duration: number;
    status: string;
    patientName: string;
    patientEmail: string;
    topCondition: string | null;
    severity: string | null;
  }[];
}

const STATUS_BADGE: Record<string, string> = {
  VERIFIED: "bg-emerald-100 text-emerald-800",
  PENDING: "bg-amber-100 text-amber-800",
  REJECTED: "bg-rose-100 text-rose-800",
  SUSPENDED: "bg-rose-100 text-rose-800",
  REVOKED: "bg-slate-200 text-slate-700",
};

function fmt(iso: string) {
  return new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

export function DoctorManagementPanel() {
  const [doctors, setDoctors] = useState<DoctorRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [selected, setSelected] = useState<DoctorRow | null>(null);
  const [schedule, setSchedule] = useState<SchedulePayload | null>(null);
  const [scheduleBusy, setScheduleBusy] = useState(false);
  const [onboardOpen, setOnboardOpen] = useState(false);
  const [banner, setBanner] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [reloadTick, setReloadTick] = useState(0);

  // Editable doctor drawer fields
  const [editSpecialty, setEditSpecialty] = useState("");
  const [editAuthority, setEditAuthority] = useState("");
  const [editRegistration, setEditRegistration] = useState("");
  const [reassignTargets, setReassignTargets] = useState<Record<string, string>>({});

  // Onboard modal fields
  const [newName, setNewName] = useState("");
  const [newEmail, setNewEmail] = useState("");
  const [newSpecialty, setNewSpecialty] = useState("General Medicine");
  const [newAuthority, setNewAuthority] = useState("TNMC");
  const [newReg, setNewReg] = useState("");
  const [autoVerify, setAutoVerify] = useState(false);

  useEffect(() => {
    let active = true;
    fetch("/api/admin/doctors", { cache: "no-store" })
      .then(async (res) => {
        const json = await res.json();
        if (!active) return;
        if (res.ok && Array.isArray(json.doctors)) {
          setDoctors(json.doctors as DoctorRow[]);
        } else {
          setBanner({ ok: false, text: json.error || "Unable to load doctors." });
        }
      })
      .catch(() => {
        if (active) setBanner({ ok: false, text: "Network error loading doctors." });
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [reloadTick]);

  async function openDoctor(doc: DoctorRow) {
    setSelected(doc);
    setEditSpecialty(doc.specialty);
    setEditAuthority(doc.credential?.authority ?? "TNMC");
    setEditRegistration(doc.credential?.registration ?? "");
    setSchedule(null);
    setScheduleBusy(true);
    try {
      const res = await fetch(`/api/admin/doctors/${encodeURIComponent(doc.id)}/schedule`, {
        cache: "no-store",
      });
      if (res.ok) setSchedule((await res.json()) as SchedulePayload);
    } finally {
      setScheduleBusy(false);
    }
  }

  async function updateDoctor(payload: Record<string, unknown>) {
    if (!selected) return;
    setBusy(true);
    setBanner(null);
    try {
      const res = await fetch(`/api/admin/doctors/${encodeURIComponent(selected.id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await res.json();
      if (!res.ok) {
        setBanner({ ok: false, text: json.error || "Update failed." });
      } else {
        setBanner({ ok: true, text: json.message || "Doctor updated." });
        setReloadTick((t) => t + 1);
        setSelected(null);
      }
    } finally {
      setBusy(false);
    }
  }

  async function handleOnboard(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setBanner(null);
    try {
      const res = await fetch("/api/admin/doctors", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fullName: newName.trim(),
          email: newEmail.trim(),
          specialty: newSpecialty.trim(),
          authority: newAuthority.trim(),
          registration: newReg.trim(),
          autoVerify,
        }),
      });
      const json = await res.json();
      if (!res.ok) {
        setBanner({ ok: false, text: json.error || "Onboarding failed." });
      } else {
        setBanner({ ok: true, text: json.message || "Doctor onboarded." });
        setOnboardOpen(false);
        setNewName("");
        setNewEmail("");
        setNewReg("");
        setAutoVerify(false);
        setReloadTick((t) => t + 1);
      }
    } finally {
      setBusy(false);
    }
  }

  async function handleReassign(appointmentId: string) {
    const targetDoctorId = reassignTargets[appointmentId];
    if (!targetDoctorId) return;
    setBusy(true);
    setBanner(null);
    try {
      const res = await fetch("/api/admin/appointments/reassign", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          appointmentId,
          targetDoctorId,
          reason: "Reassigned via Admin Doctor Management",
        }),
      });
      const json = await res.json();
      if (!res.ok) {
        setBanner({ ok: false, text: json.error || "Reassignment failed." });
      } else {
        setBanner({ ok: true, text: json.message || "Reassigned!" });
        setReloadTick((t) => t + 1);
        if (selected) void openDoctor(selected);
      }
    } finally {
      setBusy(false);
    }
  }

  const verifiedDoctors = useMemo(
    () => doctors.filter((d) => d.credential?.status === "VERIFIED"),
    [doctors],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return doctors.filter((d) => {
      const st = d.credential?.status ?? "PENDING";
      if (statusFilter !== "ALL" && st !== statusFilter) return false;
      if (!q) return true;
      return (
        d.fullName.toLowerCase().includes(q) ||
        d.email.toLowerCase().includes(q) ||
        d.specialty.toLowerCase().includes(q) ||
        (d.credential?.registration ?? "").toLowerCase().includes(q)
      );
    });
  }, [doctors, query, statusFilter]);

  const kpis = useMemo(
    () => ({
      total: doctors.length,
      verified: doctors.filter((d) => d.credential?.status === "VERIFIED").length,
      pending: doctors.filter((d) => (d.credential?.status ?? "PENDING") === "PENDING").length,
      suspended: doctors.filter((d) => d.credential?.status === "SUSPENDED").length,
      slots: doctors.reduce((acc, d) => acc + d.upcomingSlots, 0),
    }),
    [doctors],
  );

  return (
    <div className="space-y-5">
      {/* KPI strip */}
      <div className="grid grid-cols-2 gap-3 max-md:[&>:last-child]:col-span-2 md:grid-cols-5">
        {[
          { label: "Total Doctors", value: kpis.total, color: "text-[#1246c8]" },
          { label: "Verified", value: kpis.verified, color: "text-emerald-700" },
          { label: "Pending Review", value: kpis.pending, color: "text-amber-700" },
          { label: "Suspended", value: kpis.suspended, color: "text-rose-700" },
          { label: "Open Slots", value: kpis.slots, color: "text-[#0f2544]" },
        ].map((k) => (
          <div
            key={k.label}
            className="rounded-2xl border border-[#dce5f7] bg-white p-4 shadow-sm"
          >
            <p className="text-[11px] font-semibold text-[#5a6b84]">{k.label}</p>
            <p className={`mt-1 font-mono text-2xl font-bold tabular-nums ${k.color}`}>
              {k.value}
            </p>
          </div>
        ))}
      </div>

      {banner && (
        <div
          className={`rounded-xl border px-4 py-2.5 text-xs font-medium ${
            banner.ok
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : "border-rose-200 bg-rose-50 text-rose-800"
          }`}
        >
          {banner.text}
        </div>
      )}

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#dce5f7] bg-white p-4 shadow-sm">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search
              size={14}
              className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-[#6c7d96]"
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search name, specialty, reg…"
              className="h-9 rounded-xl border border-[#d6e0f2] bg-[#f8faff] pl-8 pr-3 text-xs text-[#0f2544] focus:border-[#1246c8] focus:bg-white focus:outline-none"
            />
          </div>
          {["ALL", "PENDING", "VERIFIED", "REJECTED", "SUSPENDED"].map((st) => (
            <button
              key={st}
              type="button"
              onClick={() => setStatusFilter(st)}
              className={`rounded-full px-3 py-1 text-[11px] font-semibold transition ${
                statusFilter === st
                  ? "bg-[#1246c8] text-white"
                  : "bg-[#eff4ff] text-[#4a5d79] hover:bg-[#dce7fc]"
              }`}
            >
              {st === "ALL" ? "All" : st}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => setOnboardOpen(true)}
          className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-[#1246c8] px-3.5 text-xs font-semibold text-white hover:bg-[#0e38a4]"
        >
          <Plus size={14} /> Onboard Doctor
        </button>
      </div>

      {/* Doctors table */}
      <section className="overflow-hidden rounded-2xl border border-[#dce5f7] bg-white shadow-sm">
        {loading ? (
          <div className="flex items-center justify-center gap-2 py-14 text-sm text-[#5a6b84]">
            <Loader2 size={18} className="animate-spin text-[#1246c8]" />
            Loading doctor directory…
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="record-table w-full min-w-[720px] text-left text-xs">
              <thead className="border-b border-[#e5ecf8] bg-[#f8faff] text-[11px] font-semibold text-[#4a5d79]">
                <tr>
                  <th className="px-4 py-3">Doctor</th>
                  <th className="px-3 py-3">Specialty</th>
                  <th className="px-3 py-3">Credential</th>
                  <th className="px-3 py-3">Workload</th>
                  <th className="px-3 py-3">Rx Issued</th>
                  <th className="px-3 py-3">Open Slots</th>
                  <th className="px-4 py-3 text-right">Manage</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#edf1f9]">
                {filtered.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-10 text-center text-[#6c7d96]">
                      No doctors match this filter.
                    </td>
                  </tr>
                ) : (
                  filtered.map((doc) => {
                    const st = doc.credential?.status ?? "PENDING";
                    return (
                      <tr key={doc.id} className="hover:bg-[#f8faff]">
                        <td data-label="Doctor" className="px-4 py-3">
                          <p className="font-bold text-[#0f2544]">{doc.fullName}</p>
                          <p className="text-[11px] text-[#5a6b84]">{doc.email}</p>
                        </td>
                        <td data-label="Specialty" className="px-3 py-3 font-medium text-[#334155]">
                          {doc.specialty}
                        </td>
                        <td data-label="Credential" className="px-3 py-3">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                              STATUS_BADGE[st] ?? STATUS_BADGE.PENDING
                            }`}
                          >
                            {st}
                          </span>
                          <p className="mt-0.5 font-mono text-[10.5px] text-[#5a6b84]">
                            {doc.credential?.registration ?? "Unregistered"}
                          </p>
                        </td>
                        <td data-label="Workload" className="px-3 py-3 text-[#334155]">
                          {doc.stats.completedVisits} done · {doc.stats.acceptedVisits} live ·{" "}
                          {doc.stats.pendingVisits} pending
                        </td>
                        <td data-label="Rx Issued" className="px-3 py-3 font-mono text-[#0f2544]">
                          {doc.stats.issuedRx}
                          {doc.stats.revokedRx > 0 && (
                            <span className="ml-1 text-rose-700">
                              ({doc.stats.revokedRx} rev)
                            </span>
                          )}
                        </td>
                        <td data-label="Open Slots" className="px-3 py-3 font-mono font-bold text-[#1246c8]">
                          {doc.upcomingSlots}
                        </td>
                        <td data-label="Manage" className="px-4 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => void openDoctor(doc)}
                            className="rounded-lg bg-[#eff4ff] px-3 py-1.5 text-[11px] font-semibold text-[#1246c8] hover:bg-[#dce7fc]"
                          >
                            Manage
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Onboard New Doctor Modal */}
      {onboardOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0f2544]/40 p-4 backdrop-blur-[2px]"
          role="dialog"
          aria-modal="true"
        >
          <form
            onSubmit={handleOnboard}
            className="w-full max-w-md space-y-4 rounded-2xl bg-white p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-base font-bold text-[#0f2544]">
                <Stethoscope size={18} className="text-[#1246c8]" />
                Onboard New Doctor
              </h3>
              <button
                type="button"
                onClick={() => setOnboardOpen(false)}
                className="rounded-lg p-1 text-[#5a6b84] hover:bg-[#f1f5fb]"
              >
                <X size={18} />
              </button>
            </div>

            <div className="space-y-3 text-xs">
              <label className="block font-medium text-[#4a5d79]">
                Full Name
                <input
                  required
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder="Dr. Arjun Raman"
                  className="mt-1 w-full rounded-xl border border-[#d6e0f2] px-3 py-2 text-sm text-[#0f2544]"
                />
              </label>
              <label className="block font-medium text-[#4a5d79]">
                Email Address
                <input
                  required
                  type="email"
                  value={newEmail}
                  onChange={(e) => setNewEmail(e.target.value)}
                  placeholder="doctor@example.com"
                  className="mt-1 w-full rounded-xl border border-[#d6e0f2] px-3 py-2 text-sm text-[#0f2544]"
                />
              </label>
              <label className="block font-medium text-[#4a5d79]">
                Specialty
                <input
                  required
                  value={newSpecialty}
                  onChange={(e) => setNewSpecialty(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-[#d6e0f2] px-3 py-2 text-sm text-[#0f2544]"
                />
              </label>
              <div className="grid grid-cols-2 gap-2">
                <label className="block font-medium text-[#4a5d79]">
                  Authority
                  <input
                    required
                    value={newAuthority}
                    onChange={(e) => setNewAuthority(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[#d6e0f2] px-3 py-2 text-sm text-[#0f2544]"
                  />
                </label>
                <label className="block font-medium text-[#4a5d79]">
                  Registration #
                  <input
                    required
                    value={newReg}
                    onChange={(e) => setNewReg(e.target.value)}
                    placeholder="TNMC-12345"
                    className="mt-1 w-full rounded-xl border border-[#d6e0f2] px-3 py-2 text-sm text-[#0f2544]"
                  />
                </label>
              </div>
              <label className="flex items-center gap-2 pt-1 text-xs text-[#334155]">
                <input
                  type="checkbox"
                  checked={autoVerify}
                  onChange={(e) => setAutoVerify(e.target.checked)}
                />
                Mark credential as VERIFIED immediately
              </label>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setOnboardOpen(false)}
                className="rounded-xl border border-[#d6e0f2] px-4 py-2 text-xs font-semibold text-[#4a5d79]"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={busy}
                className="rounded-xl bg-[#1246c8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0e38a4] disabled:opacity-50"
              >
                {busy ? "Creating…" : "Create & Send OTP"}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Doctor Detail & Reassignment Drawer */}
      {selected && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-[#0f2544]/40 backdrop-blur-[2px]"
          role="dialog"
          aria-modal="true"
        >
          <div className="flex h-full w-full max-w-xl flex-col bg-white shadow-2xl">
            <header className="flex items-center justify-between border-b border-[#e5ecf8] px-6 py-4">
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#1246c8]">
                  Doctor Profile &amp; Schedule
                </p>
                <h3 className="text-lg font-bold text-[#0f2544]">
                  {selected.fullName}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#f1f5fb] text-[#4a5d79]"
              >
                <X size={18} />
              </button>
            </header>

            <div data-lenis-prevent className="flex-1 space-y-5 overflow-y-auto p-6 text-xs">
              {/* Editable Profile */}
              <section className="space-y-3 rounded-2xl border border-[#dce5f7] bg-[#f8faff] p-4">
                <p className="font-bold text-[#0f2544]">Credential &amp; Specialty</p>
                <label className="block text-[#4a5d79]">
                  Specialty
                  <input
                    value={editSpecialty}
                    onChange={(e) => setEditSpecialty(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-[#d6e0f2] bg-white px-3 py-1.5 text-sm text-[#0f2544]"
                  />
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <label className="block text-[#4a5d79]">
                    Authority
                    <input
                      value={editAuthority}
                      onChange={(e) => setEditAuthority(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-[#d6e0f2] bg-white px-3 py-1.5 text-sm text-[#0f2544]"
                    />
                  </label>
                  <label className="block text-[#4a5d79]">
                    Registration #
                    <input
                      value={editRegistration}
                      onChange={(e) => setEditRegistration(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-[#d6e0f2] bg-white px-3 py-1.5 text-sm text-[#0f2544]"
                    />
                  </label>
                </div>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void updateDoctor({
                        specialty: editSpecialty,
                        authority: editAuthority,
                        registration: editRegistration,
                      })
                    }
                    className="inline-flex items-center gap-1 rounded-lg bg-[#1246c8] px-3 py-1.5 font-semibold text-white"
                  >
                    <CheckCircle2 size={13} /> Save Info
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void updateDoctor({ status: "VERIFIED" })}
                    className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-semibold text-white"
                  >
                    <ShieldCheck size={13} /> Verify
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      const reason = prompt("Reason for rejecting credential:");
                      if (reason && reason.trim().length >= 3) {
                        void updateDoctor({ status: "REJECTED", reason: reason.trim() });
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded-lg bg-amber-100 px-3 py-1.5 font-semibold text-amber-900"
                  >
                    Reject
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      const reason = prompt("Reason for suspending doctor:");
                      if (reason && reason.trim().length >= 3) {
                        void updateDoctor({ status: "SUSPENDED", reason: reason.trim() });
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded-lg bg-rose-100 px-3 py-1.5 font-semibold text-rose-800"
                  >
                    <ShieldAlert size={13} /> Suspend
                  </button>
                </div>
              </section>

              {/* Schedule & Appointment Reassignment */}
              <section className="space-y-3">
                <h4 className="flex items-center gap-1.5 text-sm font-bold text-[#0f2544]">
                  <CalendarClock size={15} className="text-[#1246c8]" />
                  Upcoming Visits &amp; Open Slots
                </h4>
                {scheduleBusy && (
                  <p className="flex items-center gap-2 text-[#5a6b84]">
                    <Loader2 size={14} className="animate-spin" /> Loading schedule…
                  </p>
                )}
                {schedule && (
                  <>
                    <div className="space-y-2">
                      {schedule.appointments.length === 0 ? (
                        <p className="text-[#6c7d96]">No pending or active visits.</p>
                      ) : (
                        schedule.appointments.map((appt) => (
                          <div
                            key={appt.id}
                            className="space-y-2 rounded-xl border border-[#e5ecf8] bg-[#fafcff] p-3"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-bold text-[#0f2544]">
                                {appt.patientName} · {fmt(appt.startsAt)}
                              </span>
                              <span className="rounded bg-[#eff4ff] px-2 py-0.5 text-[10px] font-semibold text-[#1246c8]">
                                {appt.status}
                              </span>
                            </div>
                            {appt.topCondition && (
                              <p className="text-[#5a6b84]">
                                Report: {appt.topCondition} ({appt.severity})
                              </p>
                            )}
                            <div className="flex flex-wrap items-center gap-2">
                              <select
                                value={reassignTargets[appt.id] ?? ""}
                                onChange={(e) =>
                                  setReassignTargets((prev) => ({
                                    ...prev,
                                    [appt.id]: e.target.value,
                                  }))
                                }
                                className="flex-1 rounded-lg border border-[#d6e0f2] bg-white px-2 py-1 text-[11px]"
                              >
                                <option value="">Reassign to verified doctor…</option>
                                {verifiedDoctors
                                  .filter((vd) => vd.id !== selected.id)
                                  .map((vd) => (
                                    <option key={vd.id} value={vd.id}>
                                      {vd.fullName} ({vd.specialty})
                                    </option>
                                  ))}
                              </select>
                              <button
                                type="button"
                                disabled={busy || !reassignTargets[appt.id]}
                                onClick={() => void handleReassign(appt.id)}
                                className="inline-flex items-center gap-1 rounded-lg bg-[#1246c8] px-2.5 py-1 text-[11px] font-semibold text-white disabled:opacity-40"
                              >
                                <ArrowRightLeft size={12} /> Move
                              </button>
                            </div>
                          </div>
                        ))
                      )}
                    </div>

                    {schedule.slots.length > 0 && (
                      <div className="pt-2">
                        <p className="mb-1.5 font-semibold text-[#4a5d79]">
                          Open Availability Slots ({schedule.slots.length})
                        </p>
                        <div className="flex flex-wrap gap-1.5">
                          {schedule.slots.map((s) => (
                            <span
                              key={s.id}
                              className="rounded-lg bg-[#eff4ff] px-2.5 py-1 font-mono text-[10.5px] font-medium text-[#1246c8]"
                            >
                              {fmt(s.startsAt)} ({s.duration}m)
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </section>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
