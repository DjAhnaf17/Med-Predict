import { Suspense } from "react";
import { notFound, redirect } from "next/navigation";
import { AlertTriangle, ShieldCheck } from "lucide-react";
import { getCurrentUser } from "@/lib/auth";
import { prisma } from "@/lib/prisma";
import { PrintControls } from "@/components/PrintControls";

function safeParse<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

async function PrintableReportContent({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const user = await getCurrentUser();
  if (!user) redirect("/login");

  const report = await prisma.symptomCheck.findUnique({
    where: { id },
    include: {
      user: {
        select: {
          id: true,
          fullName: true,
          email: true,
          patientProfile: true,
        },
      },
    },
  });

  if (!report) notFound();
  if (report.userId !== user.id && user.role !== "ADMIN") {
    redirect("/dashboard");
  }

  const symptoms = safeParse<string[]>(report.symptoms, []);
  const predictions = safeParse<{ disease: string; probability: number }[]>(
    report.predictions,
    []
  );
  const conditions = safeParse<string[]>(
    report.user.patientProfile?.preExistingConditions,
    []
  );
  const allergies = safeParse<string[]>(
    report.user.patientProfile?.allergies,
    []
  );

  const dateStr = new Intl.DateTimeFormat("en-GB", {
    day: "2-digit",
    month: "long",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(report.createdAt);

  return (
    <div className="min-h-screen bg-[#eef3fd] px-4 py-8 print:bg-white print:p-0">
      <div className="mx-auto max-w-3xl">
        <PrintControls
          backHref={user.role === "ADMIN" && report.userId !== user.id ? "/admin" : "/dashboard"}
        />

        <article className="rounded-2xl border border-[#dce5f7] bg-white p-8 shadow-sm print:rounded-none print:border-0 print:shadow-none">
          <header className="flex flex-wrap items-start justify-between gap-4 border-b border-[#e3eaf7] pb-5">
            <div>
              <p className="text-lg font-bold text-[#1246c8]">Med-Predict</p>
              <h1 className="mt-1 text-2xl font-bold text-[#0f2544]">
                Patient Visit Summary
              </h1>
              <p className="mt-1 text-xs text-[#5a6b84]">
                Generated {dateStr} · Report ID: {report.id.slice(-10).toUpperCase()}
              </p>
            </div>
            <div className="flex items-center gap-1.5 rounded-lg bg-[#eff4ff] px-3 py-1.5 text-[11px] font-semibold text-[#1246c8]">
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>Educational Summary</span>
            </div>
          </header>

          {/* Patient Info */}
          <section className="mt-6 grid grid-cols-2 gap-4 rounded-xl bg-[#f6f8fc] p-4 text-xs sm:grid-cols-4">
            <div>
              <p className="font-semibold text-[#5a6b84]">Patient</p>
              <p className="mt-0.5 font-bold text-[#0f2544]">
                {report.user.fullName}
              </p>
            </div>
            <div>
              <p className="font-semibold text-[#5a6b84]">Sex</p>
              <p className="mt-0.5 font-medium text-[#0f2544]">
                {report.user.patientProfile?.sex ?? "Not set"}
              </p>
            </div>
            <div>
              <p className="font-semibold text-[#5a6b84]">Severity</p>
              <p className="mt-0.5 font-bold capitalize text-[#1246c8]">
                {report.severity}
              </p>
            </div>
            <div>
              <p className="font-semibold text-[#5a6b84]">Allergies</p>
              <p className="mt-0.5 font-medium text-[#0f2544]">
                {allergies.join(", ") || "None listed"}
              </p>
            </div>
          </section>

          {conditions.length > 0 && (
            <section className="mt-4 text-xs text-[#3d4f69]">
              <strong className="text-[#0f2544]">Pre-existing conditions:</strong>{" "}
              {conditions.join(", ")}
            </section>
          )}

          {/* Emergency Banner */}
          {report.isEmergency && (
            <div className="mt-5 flex items-start gap-2.5 rounded-xl border border-[#f2b5a8] bg-[#fef1ee] p-4 text-xs text-[#a63421]">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#d14d35]" />
              <div>
                <p className="font-bold">Emergency Warning Triggered</p>
                <p className="mt-0.5">
                  {report.emergencyReason ??
                    "Please seek immediate emergency medical care."}
                </p>
              </div>
            </div>
          )}

          {/* Symptoms */}
          <section className="mt-6">
            <h2 className="text-sm font-bold text-[#0f2544]">
              Reported Symptoms
            </h2>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {symptoms.map((sym) => (
                <span
                  key={sym}
                  className="rounded-md bg-[#eff4ff] px-2.5 py-1 text-xs font-medium capitalize text-[#1246c8]"
                >
                  {sym}
                </span>
              ))}
            </div>
            {report.notes && (
              <p className="mt-3 text-xs leading-relaxed text-[#4a5d79]">
                <strong className="text-[#0f2544]">Notes:</strong> {report.notes}
              </p>
            )}
          </section>

          {/* Predictions */}
          {predictions.length > 0 && (
            <section className="mt-6">
              <h2 className="text-sm font-bold text-[#0f2544]">
                Top Probable Matches (ML Estimate)
              </h2>
              <div className="mt-3 space-y-2.5">
                {predictions.map((p, i) => (
                  <div
                    key={p.disease}
                    className="flex items-center gap-3 text-xs"
                  >
                    <span className="w-44 truncate font-medium text-[#0f2544]">
                      {i + 1}. {p.disease}
                    </span>
                    <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#e6edf9]">
                      <div
                        className="h-full rounded-full bg-[#1246c8]"
                        style={{
                          width: `${Math.max(2, Math.round(p.probability * 100))}%`,
                        }}
                      />
                    </div>
                    <span className="w-10 text-right font-bold text-[#1246c8]">
                      {Math.round(p.probability * 100)}%
                    </span>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Questions to ask */}
          <section className="mt-6 rounded-xl bg-[#f6f8fc] p-4">
            <h2 className="text-sm font-bold text-[#0f2544]">
              Suggested Questions for Your Doctor
            </h2>
            <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-[#3d4f69]">
              <li>
                Could these symptoms be related to {report.topCondition} or
                another condition?
              </li>
              <li>What diagnostic tests or checks should I schedule next?</li>
              <li>What warning signs mean I should seek urgent care?</li>
            </ul>
          </section>

          <footer className="mt-8 border-t border-[#e3eaf7] pt-4 text-[11px] leading-relaxed text-[#6c7d96]">
            <strong>Medical Disclaimer:</strong> This summary is for
            informational and educational use only. It does not constitute a
            medical diagnosis, prescription, or treatment plan. Always consult a
            licensed healthcare professional.
          </footer>
        </article>
      </div>
    </div>
  );
}

export default function PrintReportPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-[#eef3fd] p-8 text-center text-xs text-[#5a6b84]">
          Loading summary…
        </div>
      }
    >
      <PrintableReportContent params={params} />
    </Suspense>
  );
}
