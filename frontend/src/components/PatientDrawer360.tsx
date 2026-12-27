"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  CalendarDays,
  CheckCircle2,
  ExternalLink,
  FileText,
  Loader2,
  LogOut,
  MailCheck,
  Printer,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
  X,
} from "lucide-react";

interface PatientDetailsResponse {
  patient: {
    id: string;
    email: string;
    fullName: string;
    role: string;
    specialty: string | null;
    emailVerifiedAt: string | null;
    consentAt: string | null;
    createdAt: string;
    activeSessionCount: number;
    suspended: boolean;
    suspensionNote: string | null;
    patientProfile: {
      id: string;
      dateOfBirth: string | null;
      sex: string | null;
      preExistingConditions: string[];
      allergies: string[];
    } | null;
  };
  symptomChecks: {
    id: string;
    symptoms: string[];
    notes: string;
    severity: string;
    topCondition: string;
    isEmergency: boolean;
    emergencyReason: string | null;
    createdAt: string;
  }[];
  visits: {
    id: string;
    startsAt: string;
    duration: number;
    status: string;
    doctorName: string;
    doctorSpecialty: string | null;
    prescription: {
      code: string;
      reference: string;
      serial: string;
      approvedAt: string;
      revoked: boolean;
    } | null;
  }[];
  demoBookings: {
    id: string;
    doctorName: string;
    specialty: string;
    area: string;
    scheduledFor: string;
    status: string;
    reason: string;
  }[];
}

function fmt(iso: string) {
  return new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

export function PatientDrawer360({
  patientId,
  onClose,
  onUpdated,
}: {
  patientId: string;
  onClose: () => void;
  onUpdated: () => void;
}) {
  const [data, setData] = useState<PatientDetailsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(
    null,
  );
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    let active = true;
    fetch(`/api/admin/patients/${encodeURIComponent(patientId)}/details`, {
      cache: "no-store",
    })
      .then(async (res) => {
        const json = await res.json();
        if (!active) return;
        if (!res.ok) {
          setMessage({ ok: false, text: json.error || "Failed to load patient." });
        } else {
          setData(json as PatientDetailsResponse);
        }
      })
      .catch(() => {
        if (active) setMessage({ ok: false, text: "Network error loading patient." });
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [patientId, reloadTick]);

  async function runAction(payload: Record<string, unknown>) {
    setBusy(true);
    setMessage(null);
    try {
      const res = await fetch(
        `/api/admin/patients/${encodeURIComponent(patientId)}/actions`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
      );
      const json = await res.json();
      if (!res.ok) {
        setMessage({ ok: false, text: json.error || "Action failed." });
      } else {
        setMessage({ ok: true, text: json.message || "Updated." });
        setReloadTick((t) => t + 1);
        onUpdated();
      }
    } catch {
      setMessage({ ok: false, text: "Network error executing action." });
    } finally {
      setBusy(false);
    }
  }

  function handleSuspendToggle() {
    if (!data) return;
    const nextSuspend = !data.patient.suspended;
    const reason = prompt(
      nextSuspend
        ? "Enter reason for suspending this account:"
        : "Enter note for restoring this account:",
    );
    if (!reason || reason.trim().length < 3) return;
    void runAction({
      action: "toggle_suspend",
      suspend: nextSuspend,
      reason: reason.trim(),
    });
  }

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-[#0f2544]/40 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-label="Patient 360 Record"
    >
      <div className="flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl">
        <header className="flex items-center justify-between border-b border-[#e5ecf8] px-6 py-4">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#1246c8]">
              Patient 360° View
            </p>
            <h2 className="text-lg font-bold text-[#0f2544]">
              {data?.patient.fullName || "Loading patient…"}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close drawer"
            className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#f1f5fb] text-[#4a5d79] hover:bg-[#e2ebfc]"
          >
            <X size={18} />
          </button>
        </header>

        <div data-lenis-prevent className="flex-1 space-y-5 overflow-y-auto p-6">
          {loading && (
            <div className="flex items-center justify-center gap-2 py-16 text-sm text-[#5a6b84]">
              <Loader2 size={18} className="animate-spin text-[#1246c8]" />
              Loading full patient history…
            </div>
          )}

          {message && (
            <div
              className={`rounded-xl border px-4 py-2.5 text-xs font-medium ${
                message.ok
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                  : "border-rose-200 bg-rose-50 text-rose-800"
              }`}
            >
              {message.text}
            </div>
          )}

          {data && (
            <>
              {/* Account summary & security status */}
              <section className="rounded-2xl border border-[#dce5f7] bg-[#f8faff] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="text-sm font-bold text-[#0f2544]">
                      {data.patient.email}
                    </p>
                    <p className="text-xs text-[#5a6b84]">
                      Joined {fmt(data.patient.createdAt)} · Active sessions:{" "}
                      <strong className="font-mono">
                        {data.patient.activeSessionCount}
                      </strong>
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        data.patient.emailVerifiedAt
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-amber-100 text-amber-800"
                      }`}
                    >
                      {data.patient.emailVerifiedAt ? (
                        <CheckCircle2 size={12} />
                      ) : (
                        <AlertTriangle size={12} />
                      )}
                      {data.patient.emailVerifiedAt ? "Verified" : "Unverified"}
                    </span>
                    {data.patient.suspended && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2.5 py-0.5 text-[11px] font-semibold text-rose-800">
                        <ShieldOff size={12} /> Suspended
                      </span>
                    )}
                  </div>
                </div>

                {data.patient.suspensionNote && (
                  <p className="rounded-lg bg-rose-50 px-3 py-1.5 text-xs text-rose-800">
                    Suspension note: {data.patient.suspensionNote}
                  </p>
                )}

                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    disabled={busy || data.patient.activeSessionCount === 0}
                    onClick={() => void runAction({ action: "force_logout" })}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#d6e0f2] bg-white px-3 py-1.5 text-xs font-semibold text-[#0f2544] hover:bg-[#eff4ff] disabled:opacity-50"
                  >
                    <LogOut size={13} /> Force Sign Out
                  </button>
                  {!data.patient.emailVerifiedAt && (
                    <>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() =>
                          void runAction({ action: "resend_activation" })
                        }
                        className="inline-flex items-center gap-1.5 rounded-lg border border-[#d6e0f2] bg-white px-3 py-1.5 text-xs font-semibold text-[#1246c8] hover:bg-[#eff4ff] disabled:opacity-50"
                      >
                        <MailCheck size={13} /> Resend Activation OTP
                      </button>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void runAction({ action: "verify_email" })}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#1246c8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#0e38a4] disabled:opacity-50"
                      >
                        <ShieldCheck size={13} /> Mark Verified
                      </button>
                    </>
                  )}
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleSuspendToggle}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold disabled:opacity-50 ${
                      data.patient.suspended
                        ? "bg-emerald-600 text-white hover:bg-emerald-700"
                        : "bg-rose-50 text-rose-700 hover:bg-rose-100"
                    }`}
                  >
                    <ShieldAlert size={13} />
                    {data.patient.suspended ? "Restore Account" : "Suspend"}
                  </button>
                </div>
              </section>

              {/* Medical Profile Chips */}
              <section className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-xl border border-[#e5ecf8] p-3.5 text-xs">
                  <p className="font-semibold text-[#4a5d79]">
                    Pre-existing Conditions
                  </p>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {(data.patient.patientProfile?.preExistingConditions ?? [])
                      .length > 0 ? (
                      data.patient.patientProfile!.preExistingConditions.map(
                        (c) => (
                          <span
                            key={c}
                            className="rounded-full bg-[#eff4ff] px-2.5 py-0.5 font-medium text-[#1246c8]"
                          >
                            {c}
                          </span>
                        ),
                      )
                    ) : (
                      <span className="text-[#6c7d96]">None recorded</span>
                    )}
                  </div>
                </div>
                <div className="rounded-xl border border-[#e5ecf8] p-3.5 text-xs">
                  <p className="font-semibold text-[#4a5d79]">Allergies</p>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {(data.patient.patientProfile?.allergies ?? []).length > 0 ? (
                      data.patient.patientProfile!.allergies.map((a) => (
                        <span
                          key={a}
                          className="rounded-full bg-rose-50 px-2.5 py-0.5 font-medium text-rose-700"
                        >
                          {a}
                        </span>
                      ))
                    ) : (
                      <span className="text-[#6c7d96]">None recorded</span>
                    )}
                  </div>
                </div>
              </section>

              {/* Symptom Checks Timeline */}
              <section className="space-y-2.5">
                <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
                  <FileText size={15} className="text-[#1246c8]" />
                  Symptom Checks ({data.symptomChecks.length})
                </h3>
                {data.symptomChecks.length === 0 ? (
                  <p className="text-xs text-[#6c7d96]">No checks yet.</p>
                ) : (
                  <div className="space-y-2">
                    {data.symptomChecks.map((c) => (
                      <div
                        key={c.id}
                        className="rounded-xl border border-[#e5ecf8] bg-[#fafcff] p-3 text-xs"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-bold text-[#1246c8]">
                            {c.topCondition}
                          </span>
                          <div className="flex items-center gap-2">
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold capitalize ${
                                c.isEmergency || c.severity === "urgent"
                                  ? "bg-rose-100 text-rose-800"
                                  : "bg-[#eff4ff] text-[#1246c8]"
                              }`}
                            >
                              {c.isEmergency ? "emergency" : c.severity}
                            </span>
                            <Link
                              href={`/reports/${c.id}/print`}
                              className="inline-flex items-center gap-1 font-semibold text-[#1246c8] hover:underline"
                            >
                              <Printer size={12} /> Print
                            </Link>
                          </div>
                        </div>
                        <p className="mt-1 capitalize text-[#5a6b84]">
                          {c.symptoms.join(", ")}
                        </p>
                        <p className="mt-1 text-[11px] text-[#6c7d96]">
                          {fmt(c.createdAt)}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* Appointments & Prescriptions */}
              <section className="space-y-2.5">
                <h3 className="flex items-center gap-2 text-sm font-bold text-[#0f2544]">
                  <CalendarDays size={15} className="text-[#1246c8]" />
                  Doctor Visits &amp; Prescriptions ({data.visits.length})
                </h3>
                {data.visits.length === 0 ? (
                  <p className="text-xs text-[#6c7d96]">
                    No video consultations recorded.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {data.visits.map((v) => (
                      <div
                        key={v.id}
                        className="rounded-xl border border-[#e5ecf8] bg-[#fafcff] p-3 text-xs space-y-1"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-bold text-[#0f2544]">
                            {v.doctorName}{" "}
                            {v.doctorSpecialty ? `· ${v.doctorSpecialty}` : ""}
                          </span>
                          <span className="rounded-md bg-[#eff4ff] px-2 py-0.5 text-[10px] font-semibold text-[#1246c8]">
                            {v.status}
                          </span>
                        </div>
                        <p className="text-[#5a6b84]">
                          {fmt(v.startsAt)} · {v.duration} min
                        </p>
                        {v.prescription && (
                          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-200 bg-emerald-50/70 px-2.5 py-1.5">
                            <span className="font-mono text-[11px] font-semibold text-emerald-900">
                              Rx {v.prescription.serial}{" "}
                              {v.prescription.revoked ? "(REVOKED)" : "(Signed)"}
                            </span>
                            <a
                              href={`/verify-prescription#${v.prescription.code}`}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 text-[11px] font-semibold text-[#1246c8] underline"
                            >
                              Verify <ExternalLink size={11} />
                            </a>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* Demo Bookings */}
              {data.demoBookings.length > 0 && (
                <section className="space-y-2.5">
                  <h3 className="text-sm font-bold text-[#0f2544]">
                    Chennai Specialist Requests ({data.demoBookings.length})
                  </h3>
                  <div className="space-y-2">
                    {data.demoBookings.map((b) => (
                      <div
                        key={b.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#e5ecf8] bg-[#fafcff] p-3 text-xs"
                      >
                        <div>
                          <p className="font-bold text-[#0f2544]">
                            {b.doctorName} · {b.area}
                          </p>
                          <p className="text-[#5a6b84]">
                            {b.specialty} · {fmt(b.scheduledFor)}
                          </p>
                        </div>
                        <span className="rounded-md bg-[#eff4ff] px-2 py-0.5 text-[10px] font-semibold text-[#1246c8]">
                          {b.status}
                        </span>
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
