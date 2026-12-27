"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import Image from "next/image";
import dynamic from "next/dynamic";
const DietPanel=dynamic(()=>import("./DietPanel"),{loading:()=> <p role="status">Loading meal planner…</p>});
import {
  AlertTriangle,
  CalendarDays,
  Check,
  Clock,
  FileText,
  LayoutGrid,
  Mail,
  Menu,
  MessageSquare,
  Printer,
  ScanLine,
  Search,
  Settings,
  ShieldCheck,
  Stethoscope,
  User,
  UserRoundCheck,
  Users,
  X,
} from "lucide-react";
import { ConversationPanel } from "./ConversationPanel";
import { BookingsPanel } from "./BookingsPanel";
import {Alerts} from "./Care";
import { Appointments, type Visit } from "./Appointments";
import { DoctorsPanel } from "./DoctorsPanel";
import { ReportScannerPanel } from "./ReportScannerPanel";
import { LogoutButton } from "./LogoutButton";
import { AnimatedNumber } from "./motion/AnimatedNumber";
import { MotionReveal } from "./motion/MotionReveal";
import { ProfilePanel } from "./ProfilePanel";
import {
  SymptomCheckPanel,
  type SavedSymptomCheck,
} from "./SymptomCheckPanel";

export interface DashboardUser {
  id: string;
  email: string;
  fullName: string;
  role: string;
  specialty?: string | null;
  illustrated?:boolean;
  consentAt: string | null;
  createdAt: string;
  patientProfile: {
    id: string;
    dateOfBirth: string | null;
    sex: string | null;
    preExistingConditions: string | null;
    allergies: string | null;
  } | null;
}

type NavKey =
  | "dashboard"
  | "doctors"
  | "appointments"
  | "ai-chat"
  | "symptom-check"
  | "lab-scanner"
  | "reports"
  | "profile"
  | "settings";

const NAV_ITEMS: { key: NavKey; label: string; icon: typeof LayoutGrid }[] = [
  { key: "dashboard", label: "Dashboard", icon: LayoutGrid },
  { key: "ai-chat", label: "AI Chat", icon: MessageSquare },
  { key: "symptom-check", label: "Symptom Check", icon: Stethoscope },
  { key: "lab-scanner", label: "Lab Scanner", icon: ScanLine },
  { key: "doctors", label: "Doctors", icon: Users },
  { key: "reports", label: "Reports", icon: FileText },
  { key: "appointments", label: "Appointments", icon: CalendarDays },
  { key: "profile", label: "Profile", icon: User },
  { key: "settings", label: "Settings", icon: Settings },
];

function parseJsonList(raw: string | null | undefined): string[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((v): v is string => typeof v === "string")
      : [];
  } catch {
    return raw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }
}

function getInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "MP";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

function formatTimeBadge(iso: string): string {
  return new Intl.DateTimeFormat("en-US", {
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(iso));
}

function formatDateShort(iso: string): string {
  return new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  }).format(new Date(iso));
}

function EmailReportButton({ reportId }: { reportId: string }) {
  const [open, setOpen] = useState(false);
  const [toEmail, setToEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<{ ok: boolean; msg: string } | null>(null);

  async function send() {
    setBusy(true);
    setStatus(null);
    try {
      const res = await fetch(`/api/reports/${encodeURIComponent(reportId)}/email`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ toEmail: toEmail.trim() }),
      });
      const json = await res.json();
      if (!res.ok) {
        setStatus({ ok: false, msg: json.error || "Could not send PDF email." });
      } else {
        setStatus({ ok: true, msg: json.message || "Report PDF emailed!" });
      }
    } catch {
      setStatus({ ok: false, msg: "Network error while emailing PDF." });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => {
          setOpen((v) => !v);
          setStatus(null);
        }}
        className="inline-flex h-7 items-center gap-1 rounded-md border border-[#1246c8]/50 bg-white px-2.5 text-[10.5px] font-semibold text-[#1246c8] hover:bg-[#eff4ff]"
      >
        <Mail className="h-3 w-3" />
        <span>Email PDF</span>
      </button>
      {open && (
        <div className="mt-2 w-72 max-w-[85vw] rounded-xl border border-[#dce5f7] bg-white p-3 text-xs shadow-lg sm:absolute sm:right-0 sm:z-20">
          <p className="font-semibold text-[#0f2544]">
            Email symptom report PDF
          </p>
          <p className="mt-0.5 text-[11px] text-[#5a6b84]">
            Leave blank to send to your account email.
          </p>
          <div className="mt-2 flex gap-1.5">
            <input
              type="email"
              value={toEmail}
              onChange={(e) => setToEmail(e.target.value)}
              placeholder="Optional recipient email"
              className="min-w-0 flex-1 rounded-lg border border-[#d6e0f2] px-2.5 py-1.5 text-[11px] focus:border-[#1246c8] focus:outline-none"
            />
            <button
              type="button"
              disabled={busy}
              onClick={send}
              className="rounded-lg bg-[#1246c8] px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-[#0e38a4] disabled:opacity-50"
            >
              {busy ? "…" : "Send"}
            </button>
          </div>
          {status && (
            <p
              className={`mt-1.5 text-[11px] font-medium ${
                status.ok ? "text-emerald-700" : "text-rose-700"
              }`}
            >
              {status.msg}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

export function DashboardClient({
  initialUser,
  initialChecks,
}: {
  initialUser: DashboardUser;
  initialChecks: SavedSymptomCheck[];
}) {
  const [user, setUser] = useState<DashboardUser>(initialUser);
  const [checks, setChecks] = useState<SavedSymptomCheck[]>(initialChecks);
  const [activeNav, setActiveNav] = useState<NavKey>("dashboard");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [dismissedIds, setDismissedIds] = useState<string[]>([]);
  const [approvedIds, setApprovedIds] = useState<string[]>([]);

  const [counts,setCounts]=useState<Record<string,number>>({});
  const [target,jump]=useState<{id:string|null}>({id:null});
  const [diet,openDiet]=useState(false);
  const doctor = user.role === "DOCTOR";
  const [visits, setVisits] = useState<Visit[]>([]);
  const [visitError, setVisitError] = useState(false);
  useEffect(() => {
    if (!doctor || activeNav === "appointments") return;
    let request: AbortController | undefined;
    async function refresh() {
      request?.abort();
      const controller = new AbortController();
      request = controller;
      try {
        const response = await fetch("/api/appointments", {cache: "no-store", signal: controller.signal});
        if (!response.ok) throw Error();
        const data = await response.json();
        if (!controller.signal.aborted) {
          setVisits(data.appointments);
          setVisitError(false);
        }
      } catch {
        if (!controller.signal.aborted) {
          setVisits([]);
          setVisitError(true);
        }
      }
    }
    void refresh();
    window.addEventListener("focus", refresh);
    return () => {
      request?.abort();
      window.removeEventListener("focus", refresh);
    };
  }, [doctor, activeNav]);

  // Silently warm up Render prediction server when a patient opens Dashboard
  useEffect(() => {
    if (doctor) return;
    fetch("/api/symptoms", { cache: "force-cache" }).catch(() => {});
  }, [doctor]);

  const pending = visits.filter(v => v.status === "PENDING").length;
  const accepted = visits.filter(v => v.status === "ACCEPTED").length;
  const completed = visits.filter(v => v.status === "COMPLETED").length;
  const shared = useMemo(() => visits.flatMap(v => v.report ? [{
    ...v.report, id: v.id, patientName: v.patient.fullName, emergencyReason: null,
  }] : []).sort((a,b) => b.createdAt.localeCompare(a.createdAt)), [visits]);
  const summaryChecks = doctor ? shared : checks;
  const initials = getInitials(doctor
    ? user.fullName.replace(/^dr\.?\s+/i, "").replace(/\s*\(demo\)$/i, "")
    : user.fullName);
  const shortPatientId = user.id.slice(-10).toUpperCase();

  const joinedLabel = useMemo(
    () => formatDateShort(user.createdAt),
    [user.createdAt]
  );

  const dateOfBirth = user.patientProfile?.dateOfBirth ?? null;
  const dobLabel = useMemo(() => {
    if (!dateOfBirth) return "Not set";
    return new Intl.DateTimeFormat("en-GB", {
      day: "2-digit",
      month: "long",
      year: "numeric",
    }).format(new Date(dateOfBirth));
  }, [dateOfBirth]);

  const conditions = parseJsonList(user.patientProfile?.preExistingConditions);
  const allergies = parseJsonList(user.patientProfile?.allergies);

  const filledFields = [
    Boolean(user.fullName),
    Boolean(user.email),
    Boolean(dateOfBirth),
    Boolean(user.patientProfile?.sex),
    conditions.length > 0,
    allergies.length > 0,
  ].filter(Boolean).length;
  const profilePercent = Math.round((filledFields / 6) * 100);

  const calendarData = useMemo(() => {
    const now = new Date();
    const year = now.getFullYear();
    const month = now.getMonth();
    const today = now.getDate();
    const monthLabel = new Intl.DateTimeFormat("en-US", {
      month: "long",
      year: "numeric",
    }).format(now);

    const firstDayIndex = new Date(year, month, 1).getDay();
    const daysInMonth = new Date(year, month + 1, 0).getDate();
    const prevMonthDays = new Date(year, month, 0).getDate();

    const cells: { day: number; inMonth: boolean; isToday: boolean }[] = [];
    for (let i = firstDayIndex - 1; i >= 0; i--) {
      cells.push({ day: prevMonthDays - i, inMonth: false, isToday: false });
    }
    for (let d = 1; d <= daysInMonth; d++) {
      cells.push({ day: d, inMonth: true, isToday: d === today });
    }
    const remaining = (7 - (cells.length % 7)) % 7;
    for (let d = 1; d <= remaining; d++) {
      cells.push({ day: d, inMonth: false, isToday: false });
    }
    return { monthLabel, cells };
  }, []);

  const [showOwn, setShowOwn] = useState(false);
  const sharedView = doctor && (activeNav !== "reports" || !showOwn);
  const displayed: (SavedSymptomCheck & {patientName?: string})[] = sharedView ? shared : checks;
  const filteredChecks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return displayed;
    return displayed.filter(
      (item) =>
        item.patientName?.toLowerCase().includes(q) ||
        item.topCondition.toLowerCase().includes(q) ||
        item.symptoms.some((s) => s.toLowerCase().includes(q)) ||
        item.notes.toLowerCase().includes(q)
    );
  }, [displayed, searchQuery]);

  // Live severity counts for bars & donut chart
  const severityCounts = useMemo(() => {
    const counts = { routine: 0, mild: 0, moderate: 0, urgent: 0 };
    for (const c of summaryChecks) {
      if (c.isEmergency || c.severity === "urgent") counts.urgent += 1;
      else if (c.severity === "moderate") counts.moderate += 1;
      else if (c.severity === "routine") counts.routine += 1;
      else counts.mild += 1;
    }
    return counts;
  }, [summaryChecks]);

  const totalChecks = summaryChecks.length;
  const donutCircumference = 2 * Math.PI * 64; // ~402.12
  const routineArc =
    totalChecks > 0
      ? ((severityCounts.routine + severityCounts.mild) / totalChecks) *
        donutCircumference
      : 0;
  const moderateArc =
    totalChecks > 0
      ? (severityCounts.moderate / totalChecks) * donutCircumference
      : 0;
  const urgentArc =
    totalChecks > 0
      ? (severityCounts.urgent / totalChecks) * donutCircumference
      : 0;

  const reminders = doctor ? [
    {id: "requests", initials: "AP", avatarBg: "bg-[#d8e4fc] text-[#1246c8]",
      title: "Review requests", subtitle: pending + " pending", action: () => setActiveNav("appointments")},
    {id: "reports", initials: "RP", avatarBg: "bg-[#fbe2dc] text-[#b4432d]",
      title: "Review reports", subtitle: shared.length + " shared", action: () => {setShowOwn(false); setActiveNav("reports");}},
  ] : [
    {
      id: "rem-profile",
      initials: "PF",
      avatarBg: "bg-[#d8e4fc] text-[#1246c8]",
      title: "Complete profile details",
      subtitle: `${profilePercent}% filled`,
      action: () => setActiveNav("profile"),
    },
    {
      id: "rem-check",
      initials: "SY",
      avatarBg: "bg-[#fbe2dc] text-[#b4432d]",
      title: "Run a symptom check",
      subtitle: totalChecks === 0 ? "No checks yet" : `${totalChecks} saved`,
      action: () => setActiveNav("symptom-check"),
    },
  ];
  const visibleReminders = reminders.filter((r) => !dismissedIds.includes(r.id));

  const historyBadges = doctor ? [
    {label: user.specialty || "Doctor", tone: "bg-[#cfe0fb] text-[#1246c8]"},
    {label: shared.length + " shared reports", tone: "bg-[#dce7fb] text-[#1246c8]"},
  ] : [
    ...(conditions.length > 0
      ? conditions.map((label, idx) => ({
          label,
          tone:
            idx % 3 === 0
              ? "bg-[#f8e6bd] text-[#8f6007]"
              : idx % 3 === 1
                ? "bg-[#cfe0fb] text-[#1246c8]"
                : "bg-[#fbe2dc] text-[#b4432d]",
        }))
      : [{ label: "No conditions", tone: "bg-[#e5ecf9] text-[#5a6b84]" }]),
    ...(allergies.length > 0
      ? allergies.map((label) => ({
          label: `Allergy: ${label}`,
          tone: "bg-[#fbe2dc] text-[#b4432d]",
        }))
      : [{ label: "No allergies", tone: "bg-[#dce7fb] text-[#1246c8]" }]),
  ];

  const todayShort = formatDateShort(new Date().toISOString());

  function handleCheckCreated(newCheck: SavedSymptomCheck) {
    setChecks((prev) => [newCheck, ...prev]);
  }

  function handleProfileUpdated(updated: {
    fullName: string;
    patientProfile: DashboardUser["patientProfile"];
  }) {
    setUser((prev) => ({
      ...prev,
      fullName: updated.fullName,
      patientProfile: updated.patientProfile,
    }));
  }

  const sidebarContent = (
    <div className="flex h-full flex-col">
      <div className="flex flex-col items-center px-4 pt-8 pb-6 text-center">
        <div className="flex h-24 w-24 items-center justify-center rounded-full bg-gradient-to-br from-[#2b63e8] to-[#1246c8] text-2xl font-bold text-white shadow-lg shadow-[#1246c8]/25 ring-4 ring-white">
          {user.illustrated?<Image src="/doctors/illustrated-physician.jpg" className="rounded-full" width={96} height={96} alt="AI illustration"/>:initials}
        </div>
        {user.illustrated&&<small className="mt-2 text-slate-600">AI illustration</small>}
        <h2 className="mt-4 max-w-[180px] truncate text-[15px] font-bold text-[#1246c8]">
          {user.fullName}
        </h2>
        <p className="mt-0.5 max-w-[185px] truncate text-[11px] font-medium text-[#6c7d96]">
          {user.email}
        </p>
        <div className="mt-3 h-px w-full bg-[#e3eaf7]" />
      </div>

      <nav aria-label="Main navigation" className="flex-1 space-y-1 px-3">
        {NAV_ITEMS.map(({ key, label, icon: Icon }) => {
          const isActive = activeNav === key;
          return (
            <button
              key={key}
              type="button"
              onClick={() => {
                setActiveNav(key);
                setMobileMenuOpen(false);
              }}
              className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1246c8]/60 ${
                isActive
                  ? "bg-[#eaf0fd] font-semibold text-[#1246c8]"
                  : "font-medium text-[#3d4f69] hover:bg-[#edf2fc] hover:text-[#1246c8]"
              }`}
            >
              <Icon
                className={`h-[18px] w-[18px] shrink-0 ${
                  isActive ? "text-[#1246c8]" : "text-[#5a6b84]"
                }`}
                aria-hidden="true"
              />
              <span>{label}</span>
            </button>
          );
        })}
      </nav>

      {user.role === "ADMIN" && (
        <div className="px-3 pt-2">
          <Link
            href="/admin"
            className="flex w-full items-center gap-3 rounded-xl bg-[#eaf0fd] px-3.5 py-2.5 text-sm font-semibold text-[#1246c8] ring-1 ring-[#cfe0fb] transition hover:bg-[#dce7fc]"
          >
            <ShieldCheck className="h-[18px] w-[18px] shrink-0" />
            <span>Admin Panel</span>
          </Link>
        </div>
      )}

      <div className="mt-auto px-3 pt-4 pb-6">
        <LogoutButton variant="sidebar" />
      </div>
    </div>
  );

  return (
    <div className="med-page-bg relative min-h-screen w-full overflow-x-hidden p-3 sm:p-5 lg:p-8">
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 overflow-hidden"
      >
        <div className="absolute -top-36 left-1/2 h-[32rem] w-[32rem] -translate-x-1/2 rounded-full border-2 border-dashed border-[#1246c8]/15" />
        <div className="absolute -bottom-24 -left-16 h-72 w-72 rounded-full bg-[#1246c8]/[0.06]" />
      </div>

      <div className="med-shell animate-fade-up relative z-10 mx-auto flex min-h-[calc(100vh-4rem)] w-full max-w-[1360px] overflow-hidden rounded-[24px] sm:rounded-[28px]">
        <aside className="hidden w-[228px] shrink-0 border-r border-[#edf1f9] bg-[#f6f8fc] lg:flex lg:flex-col">
          {sidebarContent}
        </aside>

        {mobileMenuOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <button
              type="button"
              aria-label="Close navigation menu"
              onClick={() => setMobileMenuOpen(false)}
              className="fixed inset-0 bg-[#0f2544]/35 backdrop-blur-[2px]"
            />
            <aside className="relative z-10 flex h-full w-64 flex-col bg-[#f6f8fc] shadow-2xl">
              <button
                type="button"
                aria-label="Close menu"
                onClick={() => setMobileMenuOpen(false)}
                className="absolute top-3 right-3 flex h-9 w-9 items-center justify-center rounded-lg text-[#5a6b84] hover:bg-[#e5ecfa]"
              >
                <X className="h-5 w-5" />
              </button>
              {sidebarContent}
            </aside>
          </div>
        )}

        <main className="flex min-w-0 flex-1 flex-col gap-5 bg-white p-4 sm:p-6">
          {/* Header Bar */}
          <header className="flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-[#f5f7fc] px-4 py-3 sm:px-6">
            <h1 className="text-xl font-bold tracking-tight text-[#0f2544] sm:text-[22px]">
              {NAV_ITEMS.find((n) => n.key === activeNav)?.label ?? "Dashboard"}
            </h1>

            <div className="flex items-center gap-2.5 sm:gap-3.5">
              <button
                type="button"
                onClick={() => setActiveNav(doctor ? "appointments" : "symptom-check")}
                aria-label={doctor ? "Open appointments" : "Start symptom check"}
                className="hidden h-9 w-9 items-center justify-center rounded-lg text-[#3d4f69] transition hover:bg-white hover:text-[#1246c8] sm:flex"
              >
                <Mail className="h-[18px] w-[18px]" aria-hidden="true" />
              </button>
              {user.role!=="ADMIN"&&<Alerts counts={setCounts} go={id=>{jump({id});setActiveNav("appointments");window.dispatchEvent(new Event("focus"))}}/>}

              <div className="relative hidden w-44 sm:block md:w-56">
                <Search
                  className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#7386a3]"
                  aria-hidden="true"
                />
                <input
                  type="search"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search checks"
                  aria-label="Search checks"
                  className="h-9 w-full rounded-lg border border-transparent bg-[#e8edf7] pr-3 pl-9 text-xs text-[#0f2544] placeholder-[#7386a3] transition focus:border-[#1246c8]/40 focus:bg-white focus:outline-none"
                />
              </div>

              <button
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                aria-label="Open navigation menu"
                className="flex h-9 w-9 items-center justify-center rounded-lg text-[#3d4f69] transition hover:bg-white hover:text-[#1246c8] lg:hidden"
              >
                <Menu className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>
          </header>

          {visitError && activeNav !== "appointments" && <p role="alert">Unable to refresh patient requests. Open Appointments to retry.</p>}
          {/* Active Tab Content */}
          {activeNav === "ai-chat" ? (
            <>
              {user.role==="PATIENT"&&<div className="flex w-fit rounded-2xl bg-slate-100 p-1 gap-1" role="group" aria-label="Choose assistant">
              {["Symptom chat","Diet assistant"].map((name,i)=><button key={name} type="button" className={"px-4 min-h-11 rounded-xl text-sm font-semibold "+(diet===!!i?"bg-white shadow-sm text-[#1246c8]":"text-slate-600")} aria-pressed={diet===!!i} onClick={()=>openDiet(!!i)}>{name}</button>)}
              </div>}
              <div hidden={diet}><ConversationPanel onCheckCreated={handleCheckCreated} /></div>
              {diet&&user.role==="PATIENT"&&<DietPanel profile={user.patientProfile}/>}
            </>
          ) : activeNav === "symptom-check" ? (
            <SymptomCheckPanel onCheckCreated={handleCheckCreated} />
          ) : activeNav === "lab-scanner" ? (
            <ReportScannerPanel />
          ) : activeNav === "doctors" ? (
            <div className="space-y-4">
              {!doctor && <button onClick={()=>setActiveNav("appointments")} className="rounded-xl bg-[#1246c8] px-4 py-3 text-sm font-semibold text-white">
                Request an appointment with an approved doctor
              </button>}
              <DoctorsPanel readOnly={doctor} />
            </div>
          ) : activeNav === "profile" ? (
            <ProfilePanel
              user={user}
              onProfileUpdated={handleProfileUpdated}
            />
          ) : activeNav === "reports" ? (
            <section className="space-y-4">
              {doctor && <div className="flex w-fit gap-1 rounded-xl bg-[#eff4ff] p-1 text-sm">
                {["Patient reports", "My checks"].map((label,i) => <button key={label}
                  aria-pressed={showOwn === Boolean(i)} onClick={()=>setShowOwn(Boolean(i))}
                  className="rounded-lg px-4 py-2 aria-pressed:bg-[#1246c8] aria-pressed:text-white">{label}</button>)}
              </div>}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-[#5a6b84]">
                  {filteredChecks.length} {sharedView ? "shared report" : "saved check"}
                  {filteredChecks.length === 1 ? "" : "s"}
                </p>
                <button
                  type="button"
                  onClick={() => setActiveNav("symptom-check")}
                  className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-[#1246c8] px-3.5 text-xs font-semibold text-white hover:bg-[#0e38a4]"
                >
                  <Stethoscope className="h-3.5 w-3.5" />
                  <span>New Check</span>
                </button>
              </div>

              {filteredChecks.length === 0 ? (
                <div className="med-card-tint flex flex-col items-center justify-center rounded-2xl px-6 py-14 text-center">
                  <div className="med-icon-ring flex h-14 w-14 items-center justify-center rounded-full">
                    <FileText className="h-6 w-6" />
                  </div>
                  <p className="mt-4 text-sm font-semibold text-[#0f2544]">
                    {sharedView ? "No shared reports found" : "No saved checks yet"}
                  </p>
                  <p className="mt-1 text-xs text-[#5a6b84]">
                    {sharedView ? "Patients can attach a report to an appointment." : "Run your first symptom check to see results here."}
                  </p>
                </div>
              ) : (
                <div className="grid gap-3.5">
                  {filteredChecks.map((item) => (
                    <article
                      key={item.id}
                      className="med-card-soft rounded-2xl p-4 sm:p-5"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="space-y-1">
                          <div className="flex items-center gap-2">
                            {item.isEmergency && (
                              <AlertTriangle className="h-4 w-4 text-[#d14d35]" />
                            )}
                            <h3 className="text-sm font-bold text-[#1246c8]">
                              {item.patientName && item.patientName + " · "}{item.topCondition}
                            </h3>
                          </div>
                          <p className="text-xs capitalize text-[#5a6b84]">
                            {item.symptoms.join(", ")}
                          </p>
                          {item.notes && (
                            <p className="text-xs text-[#4a5d79]">
                              Note: {item.notes}
                            </p>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="rounded-md bg-[#eff4ff] px-2.5 py-1 text-[10.5px] font-semibold capitalize text-[#1246c8]">
                            {item.severity}
                          </span>
                          {sharedView ? (
                            <button className="text-xs font-semibold text-blue-700" onClick={()=>setActiveNav("appointments")}>Appointments</button>
                          ) : (
                            <>
                              <Link
                                href={`/reports/${item.id}/print`}
                                className="inline-flex h-7 items-center gap-1 rounded-md border border-[#1246c8]/50 bg-white px-2.5 text-[10.5px] font-semibold text-[#1246c8] hover:bg-[#eff4ff]"
                              >
                                <Printer className="h-3 w-3" />
                                <span>PDF</span>
                              </Link>
                              <EmailReportButton reportId={item.id} />
                            </>
                          )}
                          <span className="text-[11px] text-[#6c7d96]">
                            {formatDateShort(item.createdAt)} ·{" "}
                            {formatTimeBadge(item.createdAt)}
                          </span>
                        </div>
                      </div>

                      {item.isEmergency && item.emergencyReason ? (
                        <p className="mt-3 rounded-lg bg-[#fef1ee] px-3 py-2 text-xs text-[#a63421]">
                          {item.emergencyReason}
                        </p>
                      ) : item.predictions.length > 0 ? (
                        <div className="mt-3 flex flex-wrap gap-2">
                          {item.predictions.slice(0, 4).map((p) => (
                            <span
                              key={p.disease}
                              className="rounded-md bg-white px-2.5 py-1 text-[11px] font-medium text-[#0f2544] ring-1 ring-[#e2ebfc]"
                            >
                              {p.disease}{" "}
                              <strong className="text-[#1246c8]">
                                {Math.round(p.probability * 100)}%
                              </strong>
                            </span>
                          ))}
                        </div>
                      ) : null}
                    </article>
                  ))}
                </div>
              )}
            </section>
          ) : activeNav === "appointments" && doctor ? (
            <Appointments counts={counts} focusId={target.id} doctor />
          ) : activeNav === "appointments" ? (
            <div className="space-y-6">
              <Appointments counts={counts} focusId={target.id} checks={checks} />
              <details className="rounded-xl bg-white p-4 text-sm">
                <summary className="cursor-pointer font-medium">Demo bookings · separate from doctor appointments</summary>
                <BookingsPanel onGoToDoctors={()=>setActiveNav("doctors")}/>
              </details>
            </div>
          ) : activeNav === "settings" ? (
            <section className="med-card-tint rounded-2xl p-10 text-center">
              <Settings className="mx-auto text-blue-700"/>
              <h2 className="my-4 font-semibold">Account settings</h2>
              <button className="rounded-xl bg-[#1246c8] px-5 py-3 text-sm text-white"
                onClick={()=>setActiveNav("profile")}>{doctor ? "View Profile" : "Edit Profile"}</button>
            </section>
          ) : (
            <>
              {/* Row 1: 3 KPI Cards with GSAP stagger & Anime.js count-up */}
              <MotionReveal
                staggerSelector=".dash-kpi"
                y={12}
                duration={0.48}
                className="grid grid-cols-1 gap-4 sm:grid-cols-3"
              >
                <article className="dash-kpi med-card-tint med-hover-lift flex items-center gap-4 rounded-2xl p-5">
                  <div className="med-icon-ring flex h-16 w-16 shrink-0 items-center justify-center rounded-full">
                    <Stethoscope className="h-7 w-7" aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <p className="text-xs font-medium text-[#4a5d79]">
                      {doctor ? "Pending Requests" : "Total Checks"}
                    </p>
                    <p className="mt-0.5 text-2xl font-bold tracking-tight text-[#0f2544]">
                      <AnimatedNumber
                        value={doctor ? pending : totalChecks}
                        pad={2}
                      />
                    </p>
                    <p className="mt-0.5 text-[11px] text-[#6c7d96]">
                      {doctor ? "Awaiting review" : "Till Today"}
                    </p>
                  </div>
                </article>

                <article className="dash-kpi med-card-tint med-hover-lift flex items-center gap-4 rounded-2xl p-5">
                  <div className="med-icon-ring flex h-16 w-16 shrink-0 items-center justify-center rounded-full">
                    <UserRoundCheck className="h-7 w-7" aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <p className="text-xs font-medium text-[#4a5d79]">
                      {doctor ? "Accepted Visits" : "Profile Complete"}
                    </p>
                    <p className="mt-0.5 text-2xl font-bold tracking-tight text-[#0f2544]">
                      {doctor ? (
                        <AnimatedNumber value={accepted} pad={2} />
                      ) : (
                        <AnimatedNumber value={profilePercent} suffix="%" />
                      )}
                    </p>
                    <p className="mt-0.5 text-[11px] text-[#6c7d96]">
                      {todayShort}
                    </p>
                  </div>
                </article>

                <article className="dash-kpi med-card-tint med-hover-lift flex items-center gap-4 rounded-2xl p-5">
                  <div className="med-icon-ring flex h-16 w-16 shrink-0 items-center justify-center rounded-full">
                    <Clock className="h-7 w-7" aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <p className="text-xs font-medium text-[#4a5d79]">
                      {doctor ? "Completed Visits" : "Saved Conditions"}
                    </p>
                    <p className="mt-0.5 text-2xl font-bold tracking-tight text-[#0f2544]">
                      <AnimatedNumber
                        value={
                          doctor
                            ? completed
                            : conditions.length + allergies.length
                        }
                        pad={2}
                      />
                    </p>
                    <p className="mt-0.5 text-[11px] text-[#6c7d96]">
                      {todayShort}
                    </p>
                  </div>
                </article>
              </MotionReveal>

              {/* Row 2: Main Summary Grid */}
              <section className="med-card-soft rounded-2xl p-4 sm:p-5">
                <div className="grid grid-cols-1 gap-5 xl:grid-cols-[0.88fr_1.05fr_1.07fr]">
                  {/* Donut Chart */}
                  <div className="flex flex-col">
                    <h2 className="text-sm font-semibold text-[#0f2544]">
                      {doctor ? "Shared report severity" : "Checks Summary " + calendarData.monthLabel}
                    </h2>
                    <div className="mt-5 flex flex-1 flex-col items-center justify-center">
                      <svg
                        viewBox="0 0 180 180"
                        className="h-44 w-44"
                        role="img"
                        aria-label="Checks summary donut chart"
                      >
                        <circle
                          cx="90"
                          cy="90"
                          r="64"
                          fill="none"
                          stroke="#cfdcf9"
                          strokeWidth="28"
                        />
                        {totalChecks > 0 && (
                          <>
                            <circle
                              cx="90"
                              cy="90"
                              r="64"
                              fill="none"
                              stroke="#1246c8"
                              strokeWidth="28"
                              strokeDasharray={`${routineArc} ${donutCircumference}`}
                              strokeDashoffset="0"
                            />
                            <circle
                              cx="90"
                              cy="90"
                              r="64"
                              fill="none"
                              stroke="#f2b73b"
                              strokeWidth="28"
                              strokeDasharray={`${moderateArc} ${donutCircumference}`}
                              strokeDashoffset={-routineArc}
                            />
                            <circle
                              cx="90"
                              cy="90"
                              r="64"
                              fill="none"
                              stroke="#e06b53"
                              strokeWidth="28"
                              strokeDasharray={`${urgentArc} ${donutCircumference}`}
                              strokeDashoffset={-(routineArc + moderateArc)}
                            />
                          </>
                        )}
                      </svg>

                      <ul className="mt-5 w-full max-w-[190px] space-y-2 text-xs text-[#3d4f69]">
                        <li className="flex items-center justify-between">
                          <span className="flex items-center gap-2">
                            <span className="h-2.5 w-2.5 rounded-[2px] bg-[#1246c8]" />
                            Routine / Mild
                          </span>
                          <span className="font-semibold">
                            {severityCounts.routine + severityCounts.mild}
                          </span>
                        </li>
                        <li className="flex items-center justify-between">
                          <span className="flex items-center gap-2">
                            <span className="h-2.5 w-2.5 rounded-[2px] bg-[#f2b73b]" />
                            Moderate
                          </span>
                          <span className="font-semibold">
                            {severityCounts.moderate}
                          </span>
                        </li>
                        <li className="flex items-center justify-between">
                          <span className="flex items-center gap-2">
                            <span className="h-2.5 w-2.5 rounded-[2px] bg-[#e06b53]" />
                            Urgent
                          </span>
                          <span className="font-semibold">
                            {severityCounts.urgent}
                          </span>
                        </li>
                      </ul>
                    </div>
                  </div>

                  {/* Recent Checks */}
                  <div className="med-card-tint flex flex-col rounded-2xl p-4">
                    <h2 className="text-sm font-semibold text-[#1246c8]">
                      {doctor ? "Recent Patient Reports" : "Recent Checks"}
                    </h2>
                    <div className="mt-3 flex items-center justify-between text-[11px] font-semibold text-[#4a5d79]">
                      <span>Condition / Symptoms</span>
                      <span>Time</span>
                    </div>

                    <ul className="mt-2.5 flex-1 space-y-2.5">
                      {filteredChecks.length === 0 ? (
                        <li className="flex flex-col items-center justify-center rounded-xl bg-white/70 px-4 py-8 text-center">
                          <p className="text-xs font-medium text-[#4a5d79]">
                            {doctor ? "No shared reports found" : "No symptom checks yet"}
                          </p>
                          <button
                            type="button"
                            onClick={() => setActiveNav(doctor ? "appointments" : "symptom-check")}
                            className="mt-3 rounded-lg bg-[#1246c8] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#0e38a4]"
                          >
                            {doctor ? "View appointments" : "Start first check"}
                          </button>
                        </li>
                      ) : (
                        filteredChecks.slice(0, 4).map((item) => (
                          <li
                            key={item.id}
                            className="flex items-center justify-between gap-2.5 rounded-xl bg-white/70 px-2.5 py-2 transition hover:bg-white"
                          >
                            <div className="flex min-w-0 items-center gap-2.5">
                              <span
                                className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-[11px] font-bold ${
                                  item.isEmergency
                                    ? "bg-[#fbe2dc] text-[#b4432d]"
                                    : "bg-[#d8e4fc] text-[#1246c8]"
                                }`}
                              >
                                {item.isEmergency
                                  ? "!"
                                  : item.topCondition.slice(0, 2).toUpperCase()}
                              </span>
                              <div className="min-w-0">
                                <p className="truncate text-xs font-semibold text-[#1246c8]">
                                  {item.patientName && item.patientName + " · "}{item.topCondition}
                                </p>
                                <p className="truncate text-[10.5px] capitalize text-[#5a6b84]">
                                  {item.symptoms.join(", ")}
                                </p>
                              </div>
                            </div>
                            <span className="shrink-0 rounded-md bg-[#cddcfb] px-2.5 py-1 text-[10.5px] font-semibold text-[#1246c8]">
                              {formatTimeBadge(item.createdAt)}
                            </span>
                          </li>
                        ))
                      )}
                    </ul>

                    <button
                      type="button"
                      onClick={() => {setShowOwn(false); setActiveNav("reports");}}
                      className="mt-3 w-fit text-xs font-semibold text-[#1246c8] hover:underline"
                    >
                      See All
                    </button>
                  </div>

                  {/* Patient Details */}
                  <div className="med-card-tint flex flex-col rounded-2xl p-4">
                    <h2 className="text-sm font-semibold text-[#1246c8]">
                      {doctor ? "Doctor Details" : "Patient Details"}
                    </h2>

                    <div className="mt-3 flex items-center justify-between gap-3">
                      <div className="flex min-w-0 items-center gap-2.5">
                        <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-[#1246c8] text-xs font-bold text-white shadow-sm">
                          {user.illustrated?<Image src="/doctors/illustrated-physician.jpg" className="rounded-full" width={96} height={96} alt="AI illustration"/>:initials}
                        </span>
                        <div className="min-w-0">
                          <p className="truncate text-sm font-bold text-[#1246c8]">
                            {user.fullName}
                          </p>
                          <p className="truncate text-[11px] text-[#5a6b84]">
                            {doctor ? "Doctor Account" : "Patient Account"}
                          </p>
                        </div>
                      </div>
                      <div className="shrink-0 text-right">
                        <p className="text-[11px] font-semibold text-[#1246c8]">
                          {doctor ? "Doctor ID" : "Patient ID"}
                        </p>
                        <p className="font-mono text-[10px] text-[#5a6b84]">
                          {shortPatientId}
                        </p>
                      </div>
                    </div>

                    <dl className="mt-4 grid grid-cols-3 gap-x-2 gap-y-3 border-t border-[#dbe5f9] pt-3.5 text-[11px]">
                      <div>
                        <dt className="font-semibold text-[#0f2544]">{doctor ? "Pending" : "D.O.B"}</dt>
                        <dd className="mt-0.5 truncate text-[#5a6b84]">
                          {doctor ? pending : dobLabel}
                        </dd>
                      </div>
                      <div>
                        <dt className="font-semibold text-[#0f2544]">{doctor ? "Accepted" : "Sex"}</dt>
                        <dd className="mt-0.5 truncate text-[#5a6b84]">
                          {doctor ? accepted : user.patientProfile?.sex ?? "Not set"}
                        </dd>
                      </div>
                      <div>
                        <dt className="font-semibold text-[#0f2544]">Role</dt>
                        <dd className="mt-0.5 truncate text-[#5a6b84]">
                          {user.role}
                        </dd>
                      </div>
                      <div>
                        <dt className="font-semibold text-[#0f2544]">
                          Reg. Date
                        </dt>
                        <dd className="mt-0.5 truncate text-[#5a6b84]">
                          {joinedLabel}
                        </dd>
                      </div>
                      <div>
                        <dt className="font-semibold text-[#0f2544]">Status</dt>
                        <dd className="mt-0.5 truncate font-medium text-[#1e9e5a]">
                          Active
                        </dd>
                      </div>
                      <div>
                        <dt className="font-semibold text-[#0f2544]">
                          {doctor ? "Completed" : "Consent"}
                        </dt>
                        <dd className="mt-0.5 truncate text-[#5a6b84]">
                          {doctor ? completed : user.consentAt ? "Accepted" : "Pending"}
                        </dd>
                      </div>
                    </dl>

                    <div className="mt-4">
                      <p className="text-[11px] font-semibold text-[#1246c8]">
                        {doctor ? "Practice" : "Health History"}
                      </p>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {historyBadges.slice(0, 4).map((badge) => (
                          <span
                            key={badge.label}
                            className={`rounded-md px-2.5 py-1 text-[10.5px] font-medium ${badge.tone}`}
                          >
                            {badge.label}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div className="mt-4 grid grid-cols-3 gap-2">
                      <button
                        type="button"
                        onClick={() => setActiveNav(doctor ? "appointments" : "symptom-check")}
                        className="inline-flex h-8 items-center justify-center gap-1 rounded-md bg-[#1246c8] px-2 text-[10.5px] font-semibold text-white transition hover:bg-[#0e38a4]"
                      >
                        <Stethoscope
                          className="h-3 w-3 shrink-0"
                          aria-hidden="true"
                        />
                        <span className="truncate">{doctor ? "Visits" : "Check"}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => {setShowOwn(false); setActiveNav("reports");}}
                        className="inline-flex h-8 items-center justify-center gap-1 rounded-md border border-[#1246c8]/60 bg-white px-2 text-[10.5px] font-semibold text-[#1246c8] transition hover:bg-[#e5edfd]"
                      >
                        <FileText
                          className="h-3 w-3 shrink-0"
                          aria-hidden="true"
                        />
                        <span className="truncate">Records</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setActiveNav("profile")}
                        className="inline-flex h-8 items-center justify-center gap-1 rounded-md border border-[#1246c8]/60 bg-white px-2 text-[10.5px] font-semibold text-[#1246c8] transition hover:bg-[#e5edfd]"
                      >
                        <User
                          className="h-3 w-3 shrink-0"
                          aria-hidden="true"
                        />
                        <span className="truncate">Profile</span>
                      </button>
                    </div>

                    <p className="mt-3 text-[10.5px] text-[#6c7d96]">
                      {doctor ? "Open Appointments to respond to patients." : "For informational use only. Consult a doctor for medical advice."}
                    </p>
                  </div>
                </div>
              </section>

              {/* Row 3: Breakdown | Reminders | Calendar */}
              <section className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                <article className="med-card-soft rounded-2xl p-5">
                  <h2 className="text-sm font-semibold text-[#0f2544]">
                    {doctor ? "Report Breakdown" : "Checks Breakdown"}
                  </h2>
                  <div className="mt-4 space-y-3.5 text-xs text-[#4a5d79]">
                    {[
                      {
                        label: "Routine",
                        count: severityCounts.routine,
                        color: "bg-[#1246c8]",
                      },
                      {
                        label: "Mild",
                        count: severityCounts.mild,
                        color: "bg-[#1e9e5a]",
                      },
                      {
                        label: "Moderate",
                        count: severityCounts.moderate,
                        color: "bg-[#e89124]",
                      },
                      {
                        label: "Urgent",
                        count: severityCounts.urgent,
                        color: "bg-[#2bb3c0]",
                      },
                    ].map((row) => {
                      const width =
                        totalChecks > 0
                          ? Math.round((row.count / totalChecks) * 100)
                          : 0;
                      return (
                        <div
                          key={row.label}
                          className="grid grid-cols-[68px_1fr_24px] items-center gap-3"
                        >
                          <span>{row.label}</span>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-[#e3eaf8]">
                            <div
                              className={`h-full rounded-full ${row.color}`}
                              style={{ width: `${width}%` }}
                            />
                          </div>
                          <span className="text-right text-[11px] font-semibold text-[#5a6b84]">
                            {row.count}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </article>

                <article className="med-card-tint rounded-2xl p-5">
                  <h2 className="text-sm font-semibold text-[#1246c8]">
                    Reminders
                  </h2>
                  <ul className="mt-3.5 space-y-3">
                    {visibleReminders.length === 0 ? (
                      <li className="py-5 text-center text-xs text-[#6c7d96]">
                        All caught up!
                      </li>
                    ) : (
                      visibleReminders.map((item) => {
                        const isDone = approvedIds.includes(item.id);
                        return (
                          <li
                            key={item.id}
                            className="flex items-center justify-between gap-2"
                          >
                            <div className="flex min-w-0 items-center gap-2.5">
                              <span
                                className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-[11px] font-bold ${item.avatarBg}`}
                              >
                                {item.initials}
                              </span>
                              <div className="min-w-0">
                                <p
                                  className={`truncate text-xs font-semibold ${
                                    isDone
                                      ? "text-[#1e9e5a] line-through"
                                      : "text-[#1246c8]"
                                  }`}
                                >
                                  {item.title}
                                </p>
                                <p className="truncate text-[10.5px] text-[#5a6b84]">
                                  {item.subtitle}
                                </p>
                              </div>
                            </div>
                            <div className="flex shrink-0 items-center gap-1.5">
                              <button
                                type="button"
                                aria-label="Mark complete"
                                onClick={() =>
                                  setApprovedIds((prev) =>
                                    prev.includes(item.id)
                                      ? prev.filter((x) => x !== item.id)
                                      : [...prev, item.id]
                                  )
                                }
                                className="flex h-6 w-6 items-center justify-center rounded bg-[#d2e0fb] text-[#1e9e5a] transition hover:bg-[#c0d4fa]"
                              >
                                <Check
                                  className="h-3.5 w-3.5"
                                  strokeWidth={2.8}
                                />
                              </button>
                              <button
                                type="button"
                                aria-label="Dismiss reminder"
                                onClick={() =>
                                  setDismissedIds((prev) => [...prev, item.id])
                                }
                                className="flex h-6 w-6 items-center justify-center rounded bg-[#fce3dc] text-[#d14d35] transition hover:bg-[#f9cfc4]"
                              >
                                <X className="h-3.5 w-3.5" strokeWidth={2.8} />
                              </button>
                              <button
                                type="button"
                                aria-label="Open task"
                                onClick={item.action}
                                className="flex h-6 w-6 items-center justify-center rounded bg-[#c9f0ec] text-[#128f88] transition hover:bg-[#b2e7e1]"
                              >
                                <MessageSquare className="h-3 w-3" />
                              </button>
                            </div>
                          </li>
                        );
                      })
                    )}
                  </ul>
                  <button
                    type="button"
                    onClick={() => {
                      setDismissedIds([]);
                      setApprovedIds([]);
                    }}
                    className="mt-3 text-xs font-semibold text-[#1246c8] hover:underline"
                  >
                    Reset
                  </button>
                </article>

                <article className="med-card-soft rounded-2xl p-5">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold text-[#1246c8]">
                      Calendar
                    </h2>
                    <span className="text-xs font-semibold text-[#1246c8]">
                      {calendarData.monthLabel}
                    </span>
                  </div>

                  <div className="mt-3.5 grid grid-cols-7 gap-y-2 text-center text-[11px]">
                    {["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"].map((day) => (
                      <span key={day} className="font-semibold text-[#0f2544]">
                        {day}
                      </span>
                    ))}
                    {calendarData.cells.map((cell, idx) => (
                      <span
                        key={`${cell.day}-${idx}`}
                        className={`mx-auto flex h-6 w-6 items-center justify-center rounded-md text-[11px] ${
                          cell.isToday
                            ? "bg-[#1246c8] font-bold text-white shadow-sm"
                            : cell.inMonth
                              ? "font-medium text-[#3d4f69]"
                              : "text-[#b6c2d6]"
                        }`}
                      >
                        {cell.day}
                      </span>
                    ))}
                  </div>
                </article>
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
