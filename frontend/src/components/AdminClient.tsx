"use client";
import {BrandLogo} from "./BrandLogo";
import { InstallButton } from "./InstallApp";
import {MobileDrawer,ThemeButton} from "./PortalControls";
import {PanelLeft} from "lucide-react";
import {CredentialQueue} from "./Care";

import { useMemo, useState, type FormEvent } from "react";
import Link from "next/link";
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  CalendarDays,
  CheckCircle2,
  Download,
  FileText,
  History,
  LayoutGrid,
  Loader2,
  Menu,
  Pencil,
  Printer,
  Save,
  Search,
  Sparkles,
  Stethoscope,
  Trash2,
  Users,
  Eye,
  X,
} from "lucide-react";
import { LogoutButton } from "./LogoutButton";
import { AdminCopilotPanel } from "./AdminCopilotPanel";
import { DoctorManagementPanel } from "./DoctorManagementPanel";
import { PatientDrawer360 } from "./PatientDrawer360";
import { AnimatedNumber } from "./motion/AnimatedNumber";
import { MotionReveal } from "./motion/MotionReveal";

export interface AdminPatient {
  id: string;
  email: string;
  fullName: string;
  role: string;
  specialty?: string | null;
  emailVerifiedAt?: string | null;
  consentAt: string | null;
  createdAt: string;
  hasEmergency?: boolean;
  latestSeverity?: string | null;
  bookingCount?: number;
  patientProfile: {
    id: string;
    dateOfBirth: string | null;
    sex: string | null;
    preExistingConditions: string[];
    allergies: string[];
  } | null;
  reportCount: number;
}

export interface AdminReport {
  id: string;
  userId: string;
  patientName: string;
  patientEmail: string;
  symptoms: string[];
  notes: string;
  severity: string;
  topCondition: string;
  predictions: { disease: string; probability: number }[];
  isEmergency: boolean;
  emergencyReason: string | null;
  createdAt: string;
}

export interface AdminBooking {
  id: string;
  doctorId: string;
  doctorName: string;
  specialty: string;
  area: string;
  phone: string;
  scheduledFor: string;
  reason: string;
  status: string;
  patientName: string;
  patientEmail: string;
}

export interface AdminAuditItem {
  id: string;
  actorEmail: string;
  action: string;
  targetType: string;
  targetId: string;
  summary: string;
  createdAt: string;
}

type AdminTab = "overview" | "copilot" | "patients" | "doctors" | "reports" | "appointments" | "audit";

function formatDate(iso: string): string {
  return new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  }).format(new Date(iso));
}

function formatDateTime(iso: string): string {
  return new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

function csvToList(raw: string): string[] {
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

const BOOKING_STATUS_BADGE: Record<string, string> = {
  PENDING: "bg-[#fde8c8] text-[#8f6007]",
  CONFIRMED: "bg-[#e2f5ea] text-[#167e46]",
  COMPLETED: "bg-[#eff4ff] text-[#1246c8]",
  CANCELLED: "bg-[#fef1ee] text-[#c23f28]",
};

export function AdminClient({
  adminName,
  adminEmail,
  initialPatients,
  initialReports,
  initialBookings,
  initialAuditLogs,
}: {
  adminName: string;
  adminEmail: string;
  initialPatients: AdminPatient[];
  initialReports: AdminReport[];
  initialBookings: AdminBooking[];
  initialAuditLogs: AdminAuditItem[];
}) {
  const [patients, setPatients] = useState<AdminPatient[]>(initialPatients);
  const [reports, setReports] = useState<AdminReport[]>(initialReports);
  const [bookings, setBookings] = useState<AdminBooking[]>(initialBookings);
  const [auditLogs] = useState<AdminAuditItem[]>(initialAuditLogs);
  const [activeTab, setActiveTab] = useState<AdminTab>("overview");
  const [compact,collapse]=useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [toast, setToast] = useState<{ type: "ok" | "err"; text: string } | null>(
    null
  );

  // Edit Patient Modal
  const [editingPatient, setEditingPatient] = useState<AdminPatient | null>(
    null
  );
  const [viewingPatientId, setViewingPatientId] = useState<string | null>(null);
  const [patientFilter, setPatientFilter] = useState<
    "all" | "emergency" | "unverified" | "allergies" | "followup"
  >("all");
  const [pName, setPName] = useState("");
  const [pRole, setPRole] = useState("PATIENT");
  const [specialty, setSpecialty] = useState("");
  const [pDob, setPDob] = useState("");
  const [pSex, setPSex] = useState("");
  const [pConditions, setPConditions] = useState("");
  const [pAllergies, setPAllergies] = useState("");
  const [savingPatient, setSavingPatient] = useState(false);

  // Edit Report Modal
  const [editingReport, setEditingReport] = useState<AdminReport | null>(null);
  const [rCondition, setRCondition] = useState("");
  const [rSeverity, setRSeverity] = useState<
    "routine" | "mild" | "moderate" | "urgent"
  >("mild");
  const [rSymptoms, setRSymptoms] = useState("");
  const [rNotes, setRNotes] = useState("");
  const [rEmergency, setREmergency] = useState(false);
  const [rEmergencyReason, setREmergencyReason] = useState("");
  const [savingReport, setSavingReport] = useState(false);

  const emergencyCount = reports.filter((r) => r.isEmergency).length;

  // Analytics: top conditions bar chart
  const topConditionsChart = useMemo(() => {
    const map = new Map<string, number>();
    for (const r of reports) {
      map.set(r.topCondition, (map.get(r.topCondition) ?? 0) + 1);
    }
    const sorted = Array.from(map.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5);
    const max = sorted[0]?.[1] ?? 1;
    return sorted.map(([name, count]) => ({
      name,
      count,
      pct: Math.max(8, Math.round((count / max) * 100)),
    }));
  }, [reports]);

  const filteredPatients = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return patients.filter((p) => {
      if (patientFilter === "emergency" && !p.hasEmergency) return false;
      if (patientFilter === "unverified" && p.emailVerifiedAt) return false;
      if (
        patientFilter === "allergies" &&
        (p.patientProfile?.allergies ?? []).length === 0
      )
        return false;
      if (
        patientFilter === "followup" &&
        !(p.hasEmergency && (p.bookingCount ?? 0) === 0)
      )
        return false;
      if (!q) return true;
      return (
        p.fullName.toLowerCase().includes(q) ||
        p.email.toLowerCase().includes(q) ||
        p.role.toLowerCase().includes(q)
      );
    });
  }, [patients, searchQuery, patientFilter]);

  const filteredReports = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return reports;
    return reports.filter(
      (r) =>
        r.patientName.toLowerCase().includes(q) ||
        r.patientEmail.toLowerCase().includes(q) ||
        r.topCondition.toLowerCase().includes(q) ||
        r.symptoms.some((s) => s.toLowerCase().includes(q))
    );
  }, [reports, searchQuery]);

  function openEditPatient(p: AdminPatient) {
    setToast(null);
    setEditingPatient(p);
    setPName(p.fullName);
    setPRole(p.role);
    setSpecialty(p.specialty ?? "");
    setPDob(
      p.patientProfile?.dateOfBirth
        ? p.patientProfile.dateOfBirth.slice(0, 10)
        : ""
    );
    setPSex(p.patientProfile?.sex ?? "");
    setPConditions((p.patientProfile?.preExistingConditions ?? []).join(", "));
    setPAllergies((p.patientProfile?.allergies ?? []).join(", "));
  }

  async function savePatient(e: FormEvent) {
    e.preventDefault();
    if (!editingPatient) return;
    setSavingPatient(true);
    setToast(null);

    try {
      const res = await fetch(`/api/admin/patients/${editingPatient.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fullName: pName.trim(),
          role: pRole,
          specialty: pRole === "DOCTOR" ? specialty : null,
          dateOfBirth: pDob || null,
          sex: pSex || null,
          preExistingConditions: csvToList(pConditions),
          allergies: csvToList(pAllergies),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setToast({
          type: "err",
          text: data.error ?? "Failed to update patient.",
        });
        return;
      }

      setPatients((prev) =>
        prev.map((item) =>
          item.id === editingPatient.id
            ? { ...data.patient, reportCount: item.reportCount }
            : item
        )
      );
      setReports((prev) =>
        prev.map((r) =>
          r.userId === editingPatient.id
            ? { ...r, patientName: data.patient.fullName }
            : r
        )
      );
      setEditingPatient(null);
      setToast({ type: "ok", text: "Patient record updated (logged)." });
    } catch {
      setToast({ type: "err", text: "Network error while saving patient." });
    } finally {
      setSavingPatient(false);
    }
  }

  async function deletePatient(p: AdminPatient) {
    if (!confirm(`Delete patient "${p.fullName}" and all their reports?`)) {
      return;
    }
    setToast(null);
    const res = await fetch(`/api/admin/patients/${p.id}`, {
      method: "DELETE",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setToast({ type: "err", text: data.error ?? "Could not delete patient." });
      return;
    }
    setPatients((prev) => prev.filter((item) => item.id !== p.id));
    setReports((prev) => prev.filter((r) => r.userId !== p.id));
    setBookings((prev) => prev.filter((b) => b.patientEmail !== p.email));
    setToast({ type: "ok", text: "Patient removed (logged)." });
  }

  function openEditReport(r: AdminReport) {
    setToast(null);
    setEditingReport(r);
    setRCondition(r.topCondition);
    setRSeverity(
      r.severity === "routine" ||
        r.severity === "moderate" ||
        r.severity === "urgent"
        ? r.severity
        : "mild"
    );
    setRSymptoms(r.symptoms.join(", "));
    setRNotes(r.notes);
    setREmergency(r.isEmergency);
    setREmergencyReason(r.emergencyReason ?? "");
  }

  async function saveReport(e: FormEvent) {
    e.preventDefault();
    if (!editingReport) return;
    setSavingReport(true);
    setToast(null);

    const parsedSymptoms = csvToList(rSymptoms);
    if (parsedSymptoms.length === 0) {
      setToast({ type: "err", text: "Enter at least one symptom." });
      setSavingReport(false);
      return;
    }

    try {
      const res = await fetch(`/api/admin/reports/${editingReport.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          topCondition: rCondition.trim(),
          severity: rSeverity,
          symptoms: parsedSymptoms,
          notes: rNotes,
          isEmergency: rEmergency,
          emergencyReason: rEmergency ? rEmergencyReason.trim() || null : null,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setToast({
          type: "err",
          text: data.error ?? "Failed to update report.",
        });
        return;
      }

      setReports((prev) =>
        prev.map((item) => (item.id === editingReport.id ? data.report : item))
      );
      setEditingReport(null);
      setToast({ type: "ok", text: "Report updated (logged)." });
    } catch {
      setToast({ type: "err", text: "Network error while saving report." });
    } finally {
      setSavingReport(false);
    }
  }

  async function deleteReport(r: AdminReport) {
    if (!confirm(`Delete report "${r.topCondition}" for ${r.patientName}?`)) {
      return;
    }
    setToast(null);
    const res = await fetch(`/api/admin/reports/${r.id}`, { method: "DELETE" });
    if (!res.ok) {
      setToast({ type: "err", text: "Could not delete report." });
      return;
    }
    setReports((prev) => prev.filter((item) => item.id !== r.id));
    setPatients((prev) =>
      prev.map((p) =>
        p.id === r.userId
          ? { ...p, reportCount: Math.max(0, p.reportCount - 1) }
          : p
      )
    );
    setToast({ type: "ok", text: "Report deleted (logged)." });
  }

  async function updateBookingStatus(id: string, status: string) {
    setToast(null);
    const res = await fetch(`/api/admin/bookings/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setToast({ type: "err", text: data.error ?? "Failed to update booking." });
      return;
    }
    setBookings((prev) => prev.map((b) => (b.id === id ? data.booking : b)));
    setToast({ type: "ok", text: `Booking marked ${status}.` });
  }

  async function deleteBooking(id: string) {
    setToast(null);
    const res = await fetch(`/api/admin/bookings/${id}`, { method: "DELETE" });
    if (res.ok) {
      setBookings((prev) => prev.filter((b) => b.id !== id));
      setToast({ type: "ok", text: "Booking deleted." });
    }
  }

  const titles:Record<AdminTab,string>={overview:"Clinical overview",patients:"Patient records",doctors:"Doctor management",reports:"Report library",appointments:"Appointments",audit:"Audit log",copilot:"AI Copilot"};
  const sidebarContent = (
    <div className="portal-nav flex h-full flex-col">
      <BrandLogo href="" />
      <p className="rail-label mb-3 px-6 text-xs font-semibold uppercase tracking-widest text-slate-500">Administration</p>
      <nav aria-label="Admin navigation" className="flex-1 space-y-1 px-3">
        {[
          { key: "overview" as const, label: "Overview", icon: LayoutGrid },
          { key: "copilot" as const, label: "AI Copilot", icon: Sparkles },
          { key: "patients" as const, label: "Patients", icon: Users },
          { key: "doctors" as const, label: "Doctors", icon: Stethoscope },
          { key: "reports" as const, label: "Reports", icon: FileText },
          {
            key: "appointments" as const,
            label: "Appointments",
            icon: CalendarDays,
          },
          { key: "audit" as const, label: "Audit Log", icon: History },
        ].map(({ key, label, icon: Icon }) => {
          const active = activeTab === key;
          return (
            <button
              key={key}
              aria-current={active?"page":undefined}
              title={label} aria-label={label}
              type="button"
              onClick={() => {
                setActiveTab(key);
                window.scrollTo(0,0);
                setMobileMenuOpen(false);
              }}
              className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm transition ${
                active
                  ? "bg-[#eaf0fd] font-semibold text-[#1246c8]"
                  : "font-medium text-[#3d4f69] hover:bg-[#edf2fc] hover:text-[#1246c8]"
              }`}
            >
              <Icon className="h-[18px] w-[18px] shrink-0" />
              <span>{label}</span>
            </button>
          );
        })}

        <div className="my-3 h-px bg-[#e3eaf7]" />

        <Link
          href="/dashboard"
          className="flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium text-[#3d4f69] transition hover:bg-[#edf2fc] hover:text-[#1246c8]"
        >
          <ArrowLeft className="h-[18px] w-[18px] shrink-0" />
          <span>Patient View</span>
        </Link>
      </nav>

      <div className="mt-auto px-3 pt-4 pb-6">
        <InstallButton />
        <LogoutButton variant="sidebar" />
      </div>
    </div>
  );

  return (
    <div className={"portal admin-portal "+(compact?"compact":"")}>
      <div className="med-shell animate-fade-up relative z-10 mx-auto flex min-h-[calc(100vh-4rem)] w-full max-w-[1360px] overflow-hidden rounded-[24px] sm:rounded-[28px]">
        <aside className="hidden w-[228px] shrink-0 border-r border-[#edf1f9] bg-[#f6f8fc] lg:flex lg:flex-col">
          {sidebarContent}
        </aside>

        {mobileMenuOpen && <MobileDrawer close={()=>setMobileMenuOpen(false)}>{sidebarContent}</MobileDrawer>}

        <main className="flex min-w-0 flex-1 flex-col gap-5 bg-white p-4 sm:p-6">
          <header className="flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-[#f5f7fc] px-4 py-3 sm:px-6">
            <div className="flex min-w-0 items-center gap-2">
              <button aria-expanded={!compact} className="icon-action hidden lg:grid" aria-label="Toggle sidebar" onClick={()=>collapse(!compact)}><PanelLeft size={19}/></button>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-[#0f2544]">
                {titles[activeTab]}
              </h1>
              <p className="text-[11px] text-[#5a6b84]">
                {adminName} <span className="hidden sm:inline">· {adminEmail}</span>
              </p>
            </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <ThemeButton/>
              <div className="admin-record-tools">
              <a
                href="/api/admin/export?type=patients"
                className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[#dce5f7] bg-white px-3 text-[11px] font-semibold text-[#1246c8] hover:bg-[#eff4ff]"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Patients CSV</span>
              </a>
              <a
                href="/api/admin/export?type=reports"
                className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-[#1246c8] px-3 text-[11px] font-semibold text-white hover:bg-[#0e38a4]"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Reports CSV</span>
              </a>
              {["overview","patients","reports","appointments"].includes(activeTab)&&<div className="relative w-40 sm:w-52">
                <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#7386a3]" />
                <input
                  type="search"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  aria-label="Search admin records" placeholder="Search records"
                  className="h-9 w-full rounded-lg bg-[#e8edf7] pr-3 pl-9 text-xs text-[#0f2544] placeholder-[#7386a3] focus:border-[#1246c8]/40 focus:bg-white focus:outline-none"
                />
              </div>}
              </div>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                aria-label="Open menu"
                className="flex h-9 w-9 items-center justify-center rounded-lg text-[#3d4f69] lg:hidden"
              >
                <Menu className="h-5 w-5" />
              </button>
            </div>
          </header>

          {toast && (
            <div
              role="status"
              className={`flex items-center justify-between gap-2 rounded-xl px-4 py-2.5 text-xs font-medium ${
                toast.type === "ok"
                  ? "bg-[#e2f5ea] text-[#167e46]"
                  : "bg-[#fef1ee] text-[#a63421]"
              }`}
            >
              <span className="flex items-center gap-2">
                {toast.type === "ok" ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                ) : (
                  <AlertCircle className="h-4 w-4 shrink-0" />
                )}
                {toast.text}
              </span>
              <button
                type="button"
                onClick={() => setToast(null)}
                aria-label="Dismiss"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {activeTab==="overview" && <>
          <section className="admin-title">
            <div><span className="eyebrow">Administration</span>
            <h2>Care operations</h2>
            <p>Review flagged reports and manage clinician access.</p></div>
            <button className="action" onClick={()=>setActiveTab("copilot")}><Sparkles size={17}/>Ask about trends</button>
          </section>
          {/* KPI Strip */}
          <MotionReveal
            staggerSelector=".admin-kpi"
            y={12}
            duration={0.45}
            className="grid grid-cols-2 gap-3 sm:gap-4 xl:grid-cols-4"
          >
            {[
              { label: "Patients", value: patients.length, icon: Users },
              { label: "Reports", value: reports.length, icon: FileText },
              {
                label: "Urgent flags",
                value: emergencyCount,
                icon: AlertTriangle,
              },
              {
                label: "Appointments",
                value: bookings.length,
                icon: CalendarDays,
              },
            ].map(({ label, value, icon: Icon }) => (
              <article
                key={label}
                className="admin-kpi med-card-tint med-hover-lift flex items-center gap-3.5 rounded-2xl p-4"
              >
                <div className="med-icon-ring flex h-12 w-12 shrink-0 items-center justify-center rounded-full">
                  <Icon className="h-5 w-5" />
                </div>
                <div className="min-w-0">
                  <p className="truncate text-[11px] font-medium text-[#4a5d79]">
                    {label}
                  </p>
                  <p className="text-xl font-bold text-[#0f2544]">
                    <AnimatedNumber value={value} />
                  </p>
                </div>
              </article>
            ))}
          </MotionReveal>

          <CredentialQueue/>
          </>}
          {/* Analytics Bar Chart */}
          {activeTab === "overview" && topConditionsChart.length > 0 && (
            <section className="med-card-soft rounded-2xl p-5">
              <h2 className="text-sm font-bold text-[#1246c8]">
                Most frequent model matches
              </h2>
              <div className="mt-4 space-y-3">
                {topConditionsChart.map((row) => (
                  <div
                    key={row.name}
                    className="grid grid-cols-[150px_1fr_36px] items-center gap-3 text-xs"
                  >
                    <span className="truncate font-medium text-[#0f2544]">
                      {row.name}
                    </span>
                    <div className="h-2.5 overflow-hidden rounded-full bg-[#e3eaf8]">
                      <div
                        className="chart-bar h-full rounded-full bg-[#1246c8]"
                        style={{ width: `${row.pct}%` }}
                      />
                    </div>
                    <span className="text-right font-bold text-[#1246c8]">
                      {row.count}
                    </span>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Patients Table */}
          {(activeTab === "overview" || activeTab === "patients") && (
            <section className="med-card-soft rounded-2xl p-4 sm:p-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-bold text-[#1246c8]">
                  Patients ({filteredPatients.length})
                </h2>
                <div className="flex flex-wrap gap-1.5">
                  {(
                    [
                      ["all", "All"],
                      ["emergency", "Emergency History"],
                      ["unverified", "Unverified Email"],
                      ["allergies", "Has Allergies"],
                      ["followup", "Follow-up Needed"],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      aria-pressed={patientFilter===key} onClick={() => setPatientFilter(key)}
                      className={`rounded-full px-2.5 py-1 text-[10.5px] font-semibold transition ${
                        patientFilter === key
                          ? "bg-[#1246c8] text-white"
                          : "bg-[#eff4ff] text-[#4a5d79] hover:bg-[#dce7fc]"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="overflow-x-auto" role="region" aria-label="Scrollable records" tabIndex={0}>
                <table className="record-table w-full min-w-[640px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#e3eaf7] text-[11px] font-semibold text-[#4a5d79]">
                      <th className="py-2.5 pr-3">Name</th>
                      <th className="py-2.5 pr-3">Email</th>
                      <th className="py-2.5 pr-3">Role</th>
                      <th className="py-2.5 pr-3">Conditions / Allergies</th>
                      <th className="py-2.5 pr-3">Reports</th>
                      <th className="py-2.5 pr-3">Joined</th>
                      <th className="py-2.5 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#edf1f9]">
                    {filteredPatients.length === 0 ? (
                      <tr>
                        <td
                          colSpan={7}
                          className="py-6 text-center text-[#6c7d96]"
                        >
                          No patients found.
                        </td>
                      </tr>
                    ) : (
                      filteredPatients.map((p) => (
                        <tr key={p.id} className="hover:bg-white">
                          <td data-label="Name" className="py-3 pr-3 font-semibold text-[#0f2544]">
                            {p.fullName}
                          </td>
                          <td data-label="Email" className="py-3 pr-3 text-[#5a6b84]">{p.email}</td>
                          <td data-label="Role" className="py-3 pr-3">
                            <span
                              className={`rounded-md px-2 py-0.5 text-[10px] font-semibold ${
                                p.role === "ADMIN"
                                  ? "bg-[#fde8c8] text-[#8f6007]"
                                  : "bg-[#eff4ff] text-[#1246c8]"
                              }`}
                            >
                              {p.role}
                            </span>
                          </td>
                          <td data-label="Conditions / Allergies" className="max-w-[200px] truncate py-3 pr-3 text-[#5a6b84]">
                            {[
                              ...(p.patientProfile?.preExistingConditions ?? []),
                              ...(p.patientProfile?.allergies ?? []),
                            ].join(", ") || "—"}
                          </td>
                          <td data-label="Reports" className="py-3 pr-3 font-semibold text-[#1246c8]">
                            {p.reportCount}
                          </td>
                          <td data-label="Joined" className="py-3 pr-3 text-[#5a6b84]">
                            {formatDate(p.createdAt)}
                          </td>
                          <td data-label="Actions" className="py-3 text-right">
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() => setViewingPatientId(p.id)}
                                className="inline-flex h-7 items-center gap-1 rounded-md border border-[#d6e0f2] bg-white px-2.5 text-[11px] font-semibold text-[#0f2544] hover:bg-[#eff4ff]"
                              >
                                <Eye className="h-3 w-3" />
                                <span>360°</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => openEditPatient(p)}
                                className="inline-flex h-7 items-center gap-1 rounded-md bg-[#eff4ff] px-2.5 text-[11px] font-semibold text-[#1246c8] hover:bg-[#dce7fc]"
                              >
                                <Pencil className="h-3 w-3" />
                                <span>Edit</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => deletePatient(p)}
                                aria-label={`Delete ${p.fullName}`}
                                className="flex h-7 w-7 items-center justify-center rounded-md bg-[#fef1ee] text-[#d14d35] hover:bg-[#f9cfc4]"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Reports Table */}
          {(activeTab === "overview" || activeTab === "reports") && (
            <section className="med-card-soft rounded-2xl p-4 sm:p-5">
              <h2 className="mb-3 text-sm font-bold text-[#1246c8]">
                Symptom Check Reports ({filteredReports.length})
              </h2>
              <div className="overflow-x-auto" role="region" aria-label="Scrollable records" tabIndex={0}>
                <table className="record-table w-full min-w-[700px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#e3eaf7] text-[11px] font-semibold text-[#4a5d79]">
                      <th className="py-2.5 pr-3">Patient</th>
                      <th className="py-2.5 pr-3">Top Condition</th>
                      <th className="py-2.5 pr-3">Symptoms</th>
                      <th className="py-2.5 pr-3">Severity</th>
                      <th className="py-2.5 pr-3">Date</th>
                      <th className="py-2.5 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#edf1f9]">
                    {filteredReports.length === 0 ? (
                      <tr>
                        <td
                          colSpan={6}
                          className="py-6 text-center text-[#6c7d96]"
                        >
                          No reports found.
                        </td>
                      </tr>
                    ) : (
                      filteredReports.map((r) => (
                        <tr key={r.id} className="hover:bg-white">
                          <td data-label="Patient" className="py-3 pr-3">
                            <p className="font-semibold text-[#0f2544]">
                              {r.patientName}
                            </p>
                            <p className="text-[10.5px] text-[#6c7d96]">
                              {r.patientEmail}
                            </p>
                          </td>
                          <td data-label="Top Condition" className="py-3 pr-3">
                            <span className="inline-flex items-center gap-1.5 font-semibold text-[#1246c8]">
                              {r.isEmergency && (
                                <AlertTriangle className="h-3.5 w-3.5 text-[#d14d35]" />
                              )}
                              {r.topCondition}
                            </span>
                          </td>
                          <td data-label="Symptoms" className="max-w-[200px] truncate py-3 pr-3 capitalize text-[#5a6b84]">
                            {r.symptoms.join(", ")}
                          </td>
                          <td data-label="Severity" className="py-3 pr-3">
                            <span
                              className={`rounded-md px-2 py-0.5 text-[10px] font-semibold capitalize ${
                                r.isEmergency || r.severity === "urgent"
                                  ? "bg-[#fef1ee] text-[#c23f28]"
                                  : r.severity === "moderate"
                                    ? "bg-[#fde8c8] text-[#8f6007]"
                                    : "bg-[#eff4ff] text-[#1246c8]"
                              }`}
                            >
                              {r.severity}
                            </span>
                          </td>
                          <td data-label="Date" className="py-3 pr-3 text-[#5a6b84]">
                            {formatDate(r.createdAt)}
                          </td>
                          <td data-label="Actions" className="py-3 text-right">
                            <div className="inline-flex items-center gap-1.5">
                              <Link
                                href={`/reports/${r.id}/print`}
                                aria-label="Print PDF"
                                className="inline-flex h-7 items-center gap-1 rounded-md border border-[#dce5f7] bg-white px-2 text-[11px] font-semibold text-[#3d4f69] hover:text-[#1246c8]"
                              >
                                <Printer className="h-3 w-3" />
                              </Link>
                              <button
                                type="button"
                                onClick={() => openEditReport(r)}
                                className="inline-flex h-7 items-center gap-1 rounded-md bg-[#eff4ff] px-2.5 text-[11px] font-semibold text-[#1246c8] hover:bg-[#dce7fc]"
                              >
                                <Pencil className="h-3 w-3" />
                                <span>Edit</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => deleteReport(r)}
                                aria-label="Delete report"
                                className="flex h-7 w-7 items-center justify-center rounded-md bg-[#fef1ee] text-[#d14d35] hover:bg-[#f9cfc4]"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Appointments Tab */}
          {activeTab === "appointments" && (
            <section className="med-card-soft rounded-2xl p-4 sm:p-5">
              <h2 className="mb-3 text-sm font-bold text-[#1246c8]">
                Demo Appointments ({bookings.length})
              </h2>
              {bookings.length === 0 ? (
                <p className="py-8 text-center text-xs text-[#6c7d96]">
                  No appointments booked yet.
                </p>
              ) : (
                <div className="overflow-x-auto" role="region" aria-label="Scrollable records" tabIndex={0}>
                  <table className="record-table w-full min-w-[680px] text-left text-xs">
                    <thead>
                      <tr className="border-b border-[#e3eaf7] text-[11px] font-semibold text-[#4a5d79]">
                        <th className="py-2.5 pr-3">Patient</th>
                        <th className="py-2.5 pr-3">Specialist</th>
                        <th className="py-2.5 pr-3">Date &amp; Time</th>
                        <th className="py-2.5 pr-3">Status</th>
                        <th className="py-2.5 text-right">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#edf1f9]">
                      {bookings.map((b) => (
                        <tr key={b.id} className="hover:bg-white">
                          <td data-label="Patient" className="py-3 pr-3">
                            <p className="font-semibold text-[#0f2544]">
                              {b.patientName}
                            </p>
                            <p className="text-[10.5px] text-[#6c7d96]">
                              {b.patientEmail}
                            </p>
                          </td>
                          <td data-label="Specialist" className="py-3 pr-3">
                            <p className="font-semibold text-[#1246c8]">
                              {b.doctorName}
                            </p>
                            <p className="text-[10.5px] text-[#5a6b84]">
                              {b.specialty} · {b.area}
                            </p>
                          </td>
                          <td data-label="Date &amp; Time" className="py-3 pr-3 text-[#4a5d79]">
                            {formatDateTime(b.scheduledFor)}
                          </td>
                          <td data-label="Status" className="py-3 pr-3">
                            <span
                              className={`rounded-md px-2 py-0.5 text-[10px] font-bold uppercase ${
                                BOOKING_STATUS_BADGE[b.status] ??
                                "bg-[#eff4ff] text-[#1246c8]"
                              }`}
                            >
                              {b.status}
                            </span>
                          </td>
                          <td data-label="Actions" className="py-3 text-right">
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() =>
                                  updateBookingStatus(b.id, "CONFIRMED")
                                }
                                className="h-7 rounded-md bg-[#e2f5ea] px-2 text-[10.5px] font-semibold text-[#167e46]"
                              >
                                Approve
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  updateBookingStatus(b.id, "COMPLETED")
                                }
                                className="h-7 rounded-md bg-[#eff4ff] px-2 text-[10.5px] font-semibold text-[#1246c8]"
                              >
                                Done
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  updateBookingStatus(b.id, "CANCELLED")
                                }
                                className="h-7 rounded-md bg-[#fef1ee] px-2 text-[10.5px] font-semibold text-[#c23f28]"
                              >
                                Cancel
                              </button>
                              <button
                                type="button"
                                onClick={() => deleteBooking(b.id)}
                                aria-label="Delete booking"
                                className="flex h-7 w-7 items-center justify-center rounded-md bg-[#fef1ee] text-[#d14d35]"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {/* Doctors Management Tab */}
          {activeTab === "doctors" && (
            <div className="space-y-5">
              <DoctorManagementPanel />
              <CredentialQueue />
            </div>
          )}

          {/* AI Copilot & Outbreak Radar Tab */}
          {activeTab === "copilot" && <AdminCopilotPanel />}

          {/* Audit Log Tab */}
          {activeTab === "audit" && (
            <section className="med-card-soft rounded-2xl p-4 sm:p-5">
              <h2 className="mb-3 text-sm font-bold text-[#1246c8]">
                Admin Audit Log ({auditLogs.length})
              </h2>
              {auditLogs.length === 0 ? (
                <p className="py-8 text-center text-xs text-[#6c7d96]">
                  No admin actions recorded yet. Every edit or delete is logged
                  automatically.
                </p>
              ) : (
                <ul className="divide-y divide-[#edf1f9] text-xs">
                  {auditLogs.map((log) => (
                    <li
                      key={log.id}
                      className="flex flex-wrap items-center justify-between gap-2 py-3"
                    >
                      <div className="space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span className="rounded bg-[#eff4ff] px-2 py-0.5 text-[10px] font-bold text-[#1246c8]">
                            {log.action}
                          </span>
                          <span className="font-semibold text-[#0f2544]">
                            {log.summary}
                          </span>
                        </div>
                        <p className="text-[11px] text-[#6c7d96]">
                          By {log.actorEmail}
                        </p>
                      </div>
                      <span className="text-[11px] text-[#5a6b84]">
                        {formatDateTime(log.createdAt)}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}
        </main>
        <nav className="bottom-bar" aria-label="Admin shortcuts">
          {([["overview",LayoutGrid],["patients",Users],["doctors",Stethoscope],["reports",FileText]] as const).map(([key,Icon])=>
          <button key={key} className="capitalize" aria-current={activeTab===key?"page":undefined} onClick={()=>{setActiveTab(key);window.scrollTo(0,0)}}><Icon size={19}/>{key}</button>)}
          <button onClick={()=>setMobileMenuOpen(true)}><Menu size={19}/>More</button>
        </nav>
      </div>

      {/* 360° Patient Drawer */}
      {viewingPatientId && (
        <PatientDrawer360
          patientId={viewingPatientId}
          onClose={() => setViewingPatientId(null)}
          onUpdated={() => {
            void fetch("/api/admin/patients", { cache: "no-store" })
              .then((r) => (r.ok ? r.json() : null))
              .then((d) => {
                if (d?.patients) setPatients(d.patients);
                if (d?.reports) setReports(d.reports);
              })
              .catch(() => undefined);
          }}
        />
      )}

      {/* Edit Patient Modal */}
      {editingPatient && (
        <div
          data-lenis-prevent
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0f2544]/40 p-4 backdrop-blur-[2px]"
        >
          <form
            onSubmit={savePatient}
            className="med-shell w-full max-w-lg space-y-4 rounded-2xl p-6"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-[#0f2544]">
                Edit Patient Record
              </h3>
              <button
                type="button"
                onClick={() => setEditingPatient(null)}
                className="flex h-8 w-8 items-center justify-center rounded-lg text-[#5a6b84] hover:bg-[#eff4ff]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-[#5a6b84]">{editingPatient.email}</p>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Full Name
                </label>
                <input
                  value={pName}
                  onChange={(e) => setPName(e.target.value)}
                  required
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Role
                </label>
                <select
                  value={pRole}
                  onChange={(e) =>
                    setPRole(e.target.value)
                  }
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                >
                  <option value="PATIENT">PATIENT</option>
                  <option value="ADMIN">ADMIN</option>
                  <option value="DOCTOR">DOCTOR</option>
                </select>
                {pRole === "DOCTOR" && <label className="mt-3 block text-xs font-medium">
                  Specialty · verify identity and credentials before approval
                  <input required minLength={2} maxLength={80} value={specialty}
                    onChange={e=>setSpecialty(e.target.value)} className="mt-1 w-full rounded-xl border border-slate-200 p-3"/>
                </label>}
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Sex
                </label>
                <select
                  value={pSex}
                  onChange={(e) => setPSex(e.target.value)}
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                >
                  <option value="">Not set</option>
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                  <option value="Other">Other</option>
                  <option value="Prefer not to say">Prefer not to say</option>
                </select>
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Date of Birth
                </label>
                <input
                  type="date"
                  value={pDob}
                  onChange={(e) => setPDob(e.target.value)}
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Pre-existing Conditions (comma-separated)
                </label>
                <input
                  value={pConditions}
                  onChange={(e) => setPConditions(e.target.value)}
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Allergies (comma-separated)
                </label>
                <input
                  value={pAllergies}
                  onChange={(e) => setPAllergies(e.target.value)}
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setEditingPatient(null)}
                className="h-10 rounded-xl border border-[#dce5f7] px-4 text-xs font-semibold text-[#4a5d79] hover:bg-[#f5f7fc]"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={savingPatient}
                className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-[#1246c8] px-5 text-xs font-semibold text-white hover:bg-[#0e38a4] disabled:opacity-60"
              >
                {savingPatient ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Save className="h-3.5 w-3.5" />
                )}
                <span>Save Changes</span>
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Edit Report Modal */}
      {editingReport && (
        <div
          data-lenis-prevent
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0f2544]/40 p-4 backdrop-blur-[2px]"
        >
          <form
            onSubmit={saveReport}
            className="med-shell w-full max-w-lg space-y-4 rounded-2xl p-6"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-[#0f2544]">
                Edit Report Record
              </h3>
              <button
                type="button"
                onClick={() => setEditingReport(null)}
                className="flex h-8 w-8 items-center justify-center rounded-lg text-[#5a6b84] hover:bg-[#eff4ff]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-[#5a6b84]">
              Patient: <strong>{editingReport.patientName}</strong> (
              {editingReport.patientEmail})
            </p>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Top Condition / Result
                </label>
                <input
                  value={rCondition}
                  onChange={(e) => setRCondition(e.target.value)}
                  required
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Severity
                </label>
                <select
                  value={rSeverity}
                  onChange={(e) =>
                    setRSeverity(
                      e.target.value as
                        | "routine"
                        | "mild"
                        | "moderate"
                        | "urgent"
                    )
                  }
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                >
                  <option value="routine">Routine</option>
                  <option value="mild">Mild</option>
                  <option value="moderate">Moderate</option>
                  <option value="urgent">Urgent</option>
                </select>
              </div>
              <div className="flex items-end pb-2">
                <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-semibold text-[#0f2544]">
                  <input
                    type="checkbox"
                    checked={rEmergency}
                    onChange={(e) => setREmergency(e.target.checked)}
                    className="h-4 w-4 accent-[#d14d35]"
                  />
                  <span>Emergency Flag</span>
                </label>
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Symptoms (comma-separated)
                </label>
                <input
                  value={rSymptoms}
                  onChange={(e) => setRSymptoms(e.target.value)}
                  required
                  className="h-10 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-semibold text-[#0f2544]">
                  Clinical / Reviewer Notes
                </label>
                <textarea
                  rows={3}
                  value={rNotes}
                  onChange={(e) => setRNotes(e.target.value)}
                  className="w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] p-3 text-sm focus:border-[#1246c8] focus:bg-white focus:outline-none"
                />
              </div>
              {rEmergency && (
                <div className="sm:col-span-2">
                  <label className="mb-1 block text-xs font-semibold text-[#a63421]">
                    Emergency Reason
                  </label>
                  <input
                    value={rEmergencyReason}
                    onChange={(e) => setREmergencyReason(e.target.value)}
                    placeholder="Reason for urgent flag"
                    className="h-10 w-full rounded-xl border border-[#f2b5a8] bg-[#fef1ee] px-3 text-sm text-[#a63421] focus:outline-none"
                  />
                </div>
              )}
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setEditingReport(null)}
                className="h-10 rounded-xl border border-[#dce5f7] px-4 text-xs font-semibold text-[#4a5d79] hover:bg-[#f5f7fc]"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={savingReport}
                className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-[#1246c8] px-5 text-xs font-semibold text-white hover:bg-[#0e38a4] disabled:opacity-60"
              >
                {savingReport ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Save className="h-3.5 w-3.5" />
                )}
                <span>Save Report</span>
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
