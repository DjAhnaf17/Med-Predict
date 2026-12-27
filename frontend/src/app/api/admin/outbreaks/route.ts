import { getCareActor } from "@/lib/auth";
import { fail, reply } from "@/lib/care";
import { prisma } from "@/lib/prisma";

interface HotspotPoint {
  area: string;
  lat: number;
  lng: number;
  bookingCount: number;
  projectedCheckCount: number;
  urgentCount: number;
  topCondition: string;
  riskScore: number;
  level: "normal" | "watch" | "surge";
  source: "recorded_bookings" | "demo_projection";
}

const CHENNAI_ZONES: { area: string; lat: number; lng: number }[] = [
  { area: "T. Nagar", lat: 13.0418, lng: 80.2341 },
  { area: "Adyar", lat: 13.0012, lng: 80.2565 },
  { area: "Velachery", lat: 12.9815, lng: 80.218 },
  { area: "Anna Nagar", lat: 13.085, lng: 80.2101 },
  { area: "Guindy", lat: 13.0067, lng: 80.2206 },
  { area: "Mylapore", lat: 13.0339, lng: 80.2619 },
  { area: "Porur", lat: 13.0382, lng: 80.1565 },
  { area: "Tambaram", lat: 12.9249, lng: 80.1 },
];

export async function GET() {
  const actor = await getCareActor();
  if (actor?.role !== "ADMIN") return fail("Admin access required.", 403);

  const d14 = new Date(Date.now() - 14 * 86_400_000);
  const [bookings, checks] = await Promise.all([
    prisma.demoBooking.findMany({
      select: { area: true, specialty: true, status: true },
      take: 500,
    }),
    prisma.symptomCheck.findMany({
      where: { createdAt: { gte: d14 } },
      select: { topCondition: true, isEmergency: true, severity: true },
      take: 400,
    }),
  ]);

  const conditionFreq = new Map<string, number>();
  for (const c of checks) {
    conditionFreq.set(c.topCondition, (conditionFreq.get(c.topCondition) ?? 0) + 1);
  }
  const rankedConditions = [...conditionFreq.entries()].sort((a, b) => b[1] - a[1]);
  const fallbackCondition = rankedConditions[0]?.[0] ?? "Viral Fever / Cold";

  const hotspots: HotspotPoint[] = CHENNAI_ZONES.map((zone, idx) => {
    const matchedBookings = bookings.filter((b) =>
      b.area.toLowerCase().includes(zone.area.toLowerCase()),
    );
    const hasRealBookings = matchedBookings.length > 0;
    const urgentFromChecks = checks.filter(
      (c, cIdx) => (c.isEmergency || c.severity === "urgent") && cIdx % CHENNAI_ZONES.length === idx,
    ).length;
    const checkSlice = checks.filter((_, cIdx) => cIdx % CHENNAI_ZONES.length === idx);
    const topCond =
      checkSlice[0]?.topCondition ??
      rankedConditions[idx % Math.max(1, rankedConditions.length)]?.[0] ??
      fallbackCondition;

    const baseScore = matchedBookings.length * 18 + checkSlice.length * 14 + urgentFromChecks * 25;
    const riskScore = Math.min(100, Math.max(12, baseScore));
    const level: HotspotPoint["level"] =
      riskScore >= 65 ? "surge" : riskScore >= 35 ? "watch" : "normal";

    return {
      area: zone.area,
      lat: zone.lat,
      lng: zone.lng,
      bookingCount: matchedBookings.length,
      projectedCheckCount: checkSlice.length,
      urgentCount: urgentFromChecks,
      topCondition: topCond,
      riskScore,
      level,
      source: hasRealBookings ? "recorded_bookings" : "demo_projection",
    };
  });

  return reply({
    windowDays: 14,
    totalRecentChecks: checks.length,
    totalBookings: bookings.length,
    hotspots: hotspots.sort((a, b) => b.riskScore - a.riskScore),
    disclaimer:
      "Anonymized area clusters combine recorded booking areas with non-GPS symptom check volume as a demo projection.",
  });
}
