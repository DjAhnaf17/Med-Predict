"use client";

import { useState, type FormEvent } from "react";
import { AlertCircle, CheckCircle2, Loader2, Save } from "lucide-react";
import type { DashboardUser } from "./DashboardClient";

interface ProfilePanelProps {
  user: DashboardUser;
  onProfileUpdated: (updated: {
    fullName: string;
    patientProfile: DashboardUser["patientProfile"];
  }) => void;
}

function listToCsv(raw: string | null | undefined): string {
  if (!raw) return "";
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.join(", ") : "";
  } catch {
    return raw;
  }
}

function csvToList(csv: string): string[] {
  return csv
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

export function ProfilePanel({ user, onProfileUpdated }: ProfilePanelProps) {
  const initialDob = user.patientProfile?.dateOfBirth
    ? user.patientProfile.dateOfBirth.slice(0, 10)
    : "";

  const [fullName, setFullName] = useState(user.fullName);
  const [dateOfBirth, setDateOfBirth] = useState(initialDob);
  const [sex, setSex] = useState(user.patientProfile?.sex ?? "");
  const [conditionsCsv, setConditionsCsv] = useState(
    listToCsv(user.patientProfile?.preExistingConditions)
  );
  const [allergiesCsv, setAllergiesCsv] = useState(
    listToCsv(user.patientProfile?.allergies)
  );

  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setSavedMsg(null);
    setIsSaving(true);

    try {
      const res = await fetch("/api/profile", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fullName: fullName.trim(),
          dateOfBirth: dateOfBirth || null,
          sex: sex || null,
          preExistingConditions: csvToList(conditionsCsv),
          allergies: csvToList(allergiesCsv),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.error ?? "Failed to update profile.");
        return;
      }

      onProfileUpdated({
        fullName: data.fullName,
        patientProfile: data.patientProfile,
      });
      setSavedMsg("Profile saved.");
    } catch {
      setError("Could not reach server. Please try again.");
    } finally {
      setIsSaving(false);
    }
  }

  if (user.role === "DOCTOR") {
    return <section className="med-card-soft max-w-2xl space-y-5 rounded-2xl p-5 sm:p-6">
      <div>
        <h2 className="text-base font-bold text-[#0f2544]">Doctor Profile</h2>
        <p className="mt-1 text-xs text-[#5a6b84]">Contact your administrator to update your professional details.</p>
      </div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {[["Full name",user.fullName],["Email",user.email],["Specialty",user.specialty || "Not set"],["Role","Doctor"]].map(([label,value]) =>
          <label key={label} className="space-y-1.5 text-xs font-semibold text-[#0f2544]">{label}
            <input value={value} readOnly className="mt-1.5 h-11 w-full rounded-xl border border-[#dce5f7] bg-[#f7f9fe] px-3.5 text-sm font-normal"/>
          </label>)}
      </div>
    </section>;
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="med-card-soft max-w-2xl space-y-5 rounded-2xl p-5 sm:p-6"
    >
      <div>
        <h2 className="text-base font-bold text-[#0f2544]">Patient Profile</h2>
        <p className="mt-1 text-xs text-[#5a6b84]">
          Update your basic health details. Everything is saved privately in
          your account database.
        </p>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-xl border border-[#f2b5a8] bg-[#fef1ee] px-3.5 py-2.5 text-xs text-[#a63421]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {savedMsg && (
        <div
          role="status"
          className="flex items-center gap-2 rounded-xl bg-[#e2f5ea] px-3.5 py-2.5 text-xs font-medium text-[#167e46]"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{savedMsg}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div className="space-y-1.5 sm:col-span-2">
          <label
            htmlFor="prof-name"
            className="block text-xs font-semibold text-[#0f2544]"
          >
            Full name
          </label>
          <input
            id="prof-name"
            type="text"
            value={fullName}
            onChange={(e) => setFullName(e.target.value)}
            required
            className="h-11 w-full rounded-xl border border-[#dce5f7] bg-white px-3.5 text-sm text-[#0f2544] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

        <div className="space-y-1.5">
          <label
            htmlFor="prof-dob"
            className="block text-xs font-semibold text-[#0f2544]"
          >
            Date of birth
          </label>
          <input
            id="prof-dob"
            type="date"
            value={dateOfBirth}
            onChange={(e) => setDateOfBirth(e.target.value)}
            className="h-11 w-full rounded-xl border border-[#dce5f7] bg-white px-3.5 text-sm text-[#0f2544] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

        <div className="space-y-1.5">
          <label
            htmlFor="prof-sex"
            className="block text-xs font-semibold text-[#0f2544]"
          >
            Sex
          </label>
          <select
            id="prof-sex"
            value={sex}
            onChange={(e) => setSex(e.target.value)}
            className="h-11 w-full rounded-xl border border-[#dce5f7] bg-white px-3.5 text-sm text-[#0f2544] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          >
            <option value="">Select…</option>
            <option value="Female">Female</option>
            <option value="Male">Male</option>
            <option value="Other">Other</option>
            <option value="Prefer not to say">Prefer not to say</option>
          </select>
        </div>

        <div className="space-y-1.5 sm:col-span-2">
          <label
            htmlFor="prof-conditions"
            className="block text-xs font-semibold text-[#0f2544]"
          >
            Pre-existing conditions (comma-separated)
          </label>
          <input
            id="prof-conditions"
            type="text"
            value={conditionsCsv}
            onChange={(e) => setConditionsCsv(e.target.value)}
            placeholder="e.g. Asthma, Hypertension"
            className="h-11 w-full rounded-xl border border-[#dce5f7] bg-white px-3.5 text-sm text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>

        <div className="space-y-1.5 sm:col-span-2">
          <label
            htmlFor="prof-allergies"
            className="block text-xs font-semibold text-[#0f2544]"
          >
            Allergies (comma-separated)
          </label>
          <input
            id="prof-allergies"
            type="text"
            value={allergiesCsv}
            onChange={(e) => setAllergiesCsv(e.target.value)}
            placeholder="e.g. Penicillin, Peanuts"
            className="h-11 w-full rounded-xl border border-[#dce5f7] bg-white px-3.5 text-sm text-[#0f2544] placeholder-[#8b9bb4] focus:border-[#1246c8] focus:outline-none focus:ring-4 focus:ring-[#1246c8]/10"
          />
        </div>
      </div>

      <button
        type="submit"
        disabled={isSaving}
        className="inline-flex h-11 items-center justify-center gap-2 rounded-xl bg-[#1246c8] px-6 text-sm font-semibold text-white shadow-md shadow-[#1246c8]/20 transition hover:bg-[#0e38a4] disabled:opacity-65"
      >
        {isSaving ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>Saving…</span>
          </>
        ) : (
          <>
            <Save className="h-4 w-4" />
            <span>Save Profile</span>
          </>
        )}
      </button>
    </form>
  );
}
