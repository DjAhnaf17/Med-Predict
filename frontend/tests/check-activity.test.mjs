import assert from "node:assert/strict";
import test from "node:test";
import { activityFor } from "../src/lib/check-activity.ts";

const today = new Date(2026, 2, 12, 10);
const check = (offset, severity = "mild", isEmergency = false) => ({
  createdAt: new Date(2026, 2, 12 + offset).toISOString(),
  severity,
  isEmergency,
});

test("counts local dates including today and groups emergency flags as urgent", () => {
  const { buckets, counts } = activityFor(
    [
      check(-7),
      check(-6, "routine"),
      check(-1),
      check(0, "mild", true),
      check(0, "moderate"),
      check(1),
      { ...check(0), createdAt: "invalid" },
    ],
    7,
    today,
  );
  assert.deepEqual(counts, {
    routine: 1,
    mild: 1,
    moderate: 1,
    urgent: 1,
    total: 4,
  });
  assert.deepEqual(
    buckets.map((b) => b.counts.total),
    [1, 0, 0, 0, 0, 1, 2],
  );
});

for (const days of [30, 90]) {
  test(
    days +
      "-day range has six continuous windows including month and year changes",
    () => {
      const checks = Array.from({ length: 100 }, (_, i) => check(-i));
      const { buckets, counts } = activityFor(checks, days, today);
      assert.equal(counts.total, days);
      assert.equal(buckets.length, 6);
      for (const bucket of buckets) assert.equal(bucket.counts.total, days / 6);
      assert.equal(buckets[0].start.toISOString(), check(1 - days).createdAt);
      assert.equal(buckets.at(-1).end.toISOString(), check(0).createdAt);
    },
  );
}

test("no sample activity is added for empty or out-of-range history", () => {
  for (const input of [[], [check(-90)]]) {
    const { counts, buckets } = activityFor(input, 90, today);
    assert.equal(counts.total, 0);
    assert.ok(buckets.every((b) => b.counts.total === 0));
  }
});
