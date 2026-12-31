export const severities = ["routine", "mild", "moderate", "urgent"] as const;
export type Severity = (typeof severities)[number];
export type RangeDays = 7 | 30 | 90;

type Check = { createdAt: string; severity: string; isEmergency: boolean };

function emptyCounts() {
  return { routine: 0, mild: 0, moderate: 0, urgent: 0, total: 0 };
}

// Calendar days, including today. Local midnight can be 23 or 25 hours apart.
export function activityFor(
  checks: readonly Check[],
  days: RangeDays,
  today: Date,
) {
  const size = days === 7 ? 1 : days / 6;
  const midnight = (offset: number) =>
    new Date(today.getFullYear(), today.getMonth(), today.getDate() + offset);
  const buckets = Array.from({ length: days / size }, (_, i) => ({
    start: midnight(1 - days + i * size),
    end: midnight((i + 1) * size - days),
    counts: emptyCounts(),
  }));
  const counts = emptyCounts();
  const tomorrow = midnight(1);
  for (const check of checks) {
    const date = new Date(check.createdAt);
    if (
      !Number.isFinite(date.getTime()) ||
      date < buckets[0].start ||
      date >= tomorrow
    )
      continue;
    const index = buckets.findIndex((bucket) => date < bucket.start);
    const bucket = buckets[index < 0 ? buckets.length - 1 : index - 1];
    const level = check.isEmergency ? "urgent" : check.severity;
    const severity = severities.find((value) => value === level);
    if (!severity) continue;
    counts[severity]++;
    counts.total++;
    bucket.counts[severity]++;
    bucket.counts.total++;
  }
  return { buckets, counts };
}
