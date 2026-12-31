"use client";

import { useState, useSyncExternalStore } from "react";
import { Activity, ChartPie, ArrowUpRight, X } from "lucide-react";
import {
  activityFor,
  severities,
  type RangeDays,
  type Severity,
} from "@/lib/check-activity";

function watchDay(update: () => void) {
  const interval = window.setInterval(update, 60_000);
  window.addEventListener("focus", update);
  return () => {
    clearInterval(interval);
    window.removeEventListener("focus", update);
  };
}

function localDay() {
  return new Date().setHours(0, 0, 0, 0);
}

const dateLabel = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
});
const weekday = new Intl.DateTimeFormat("en-GB", { weekday: "short" });

function period(start: Date, end: Date) {
  if (+start === +end) return dateLabel.format(start);
  const first =
    start.getMonth() === end.getMonth()
      ? start.getDate()
      : dateLabel.format(start);
  return first + "–" + dateLabel.format(end);
}

export function HealthActivity({
  checks,
  doctor,
  onStart,
}: {
  checks: Parameters<typeof activityFor>[0];
  doctor: boolean;
  onStart: () => void;
}) {
  const today = useSyncExternalStore(watchDay, localDay, () => null);
  const [days, setDays] = useState<RangeDays>(30);
  const [selected, select] = useState<number | null>(null);
  const [filter, setFilter] = useState<Severity | null>(null);
  if (today === null)
    return (
      <div className="health-loading surface" aria-label="Loading activity" />
    );

  const { buckets, counts } = activityFor(checks, days, new Date(today));
  const focus = selected === null ? null : buckets[selected];
  const breakdown = focus?.counts ?? counts;
  const metric = filter ?? "total";
  const peak = Math.max(1, ...buckets.map((b) => b.counts[metric]));
  const unit = doctor ? "report" : "check";
  const label = (n: number) =>
    n + " " + (filter ? filter + " " : "") + unit + (n === 1 ? "" : "s");
  const range = period(buckets[0].start, buckets[buckets.length - 1].end);
  const scope = focus ? period(focus.start, focus.end) : range;
  const colors = severities.map((level, index) => {
    const before = severities
      .slice(0, index)
      .reduce((sum, key) => sum + breakdown[key], 0);
    const percent = 100 / (breakdown.total || 1);
    const color =
      filter && filter !== level ? "var(--line)" : "var(--" + level + ")";
    return (
      color +
      " " +
      before * percent +
      "% " +
      (before + breakdown[level]) * percent +
      "%"
    );
  });

  return (
    <section className="health-activity" aria-label="Health activity">
      <article className="surface activity-trend">
        <div className="activity-heading">
          <h2>
            <Activity size={19} aria-hidden />
            {doctor ? "Shared reports" : "Symptom checks"}
          </h2>
          <div
            className="activity-ranges"
            role="group"
            aria-label="Chart date range"
          >
            {([7, 30, 90] as const).map((value) => (
              <button
                key={value}
                aria-label={value + "D, last " + value + " days"}
                aria-pressed={days === value}
                onClick={() => {
                  setDays(value);
                  select(null);
                  setFilter(null);
                }}
              >
                {value}D
              </button>
            ))}
          </div>
        </div>
        <div className="activity-caption" aria-live="polite">
          <strong>{label(counts[metric])}</strong> · {range} ·{" "}
          {days === 7 ? "Daily" : days / 6 + "-day groups"}
          {!doctor && checks.length >= 50 && (
            <span> · Latest {checks.length} saved</span>
          )}
        </div>
        {counts.total ? (
          <div
            className="activity-bars"
            role="group"
            aria-label="Select a period to see its severity breakdown"
          >
            {buckets.map(({ start, end, counts: values }, index) => (
              <button
                key={+start}
                aria-pressed={selected === index}
                title={period(start, end) + " · " + label(values[metric])}
                onClick={() => select(selected === index ? null : index)}
              >
                <span className="bar-track">
                  <span
                    className="bar-fill"
                    data-level={filter}
                    style={{ height: (values[metric] / peak) * 100 + "%" }}
                  >
                    <strong>{values[metric]}</strong>
                  </span>
                </span>
                <span className="bar-label">
                  {days === 7 ? weekday.format(start) : dateLabel.format(start)}
                </span>
                <span className="sr-only">
                  {days === 7 ? dateLabel.format(start) : " through " + dateLabel.format(end)}
                </span>
              </button>
            ))}
          </div>
        ) : (
          <div className="activity-empty">
            <p>
              {doctor ? "No shared reports" : "No saved checks"} in this period.
            </p>
            <button className="sub-action" onClick={onStart}>
              {doctor ? "View appointments" : "Start a symptom check"}{" "}
              <ArrowUpRight size={16} />
            </button>
          </div>
        )}
      </article>

      <article className="surface activity-severity">
        <div className="activity-heading">
          <h2>
            <ChartPie size={18} aria-hidden />
            Severity
          </h2>
          {(focus || filter) && (
            <button
              className="activity-reset"
              onClick={() => {
                select(null);
                setFilter(null);
              }}
            >
              <X size={14} /> Reset
            </button>
          )}
        </div>
        <p className="activity-caption" aria-live="polite">
          {focus || filter
            ? scope + " · " + label(breakdown[metric])
            : counts.total
              ? "Select a severity to filter the chart"
              : "No activity in this period"}
        </p>
        <div className="severity-body">
          <div
            className="severity-ring"
            aria-hidden
            style={{
              background: breakdown.total
                ? "conic-gradient(" + colors.join(",") + ")"
                : "var(--line)",
            }}
          >
            <div>
              <strong>
                {filter && breakdown.total
                  ? Math.round((100 * breakdown[filter]) / breakdown.total) +
                    "%"
                  : breakdown.total}
              </strong>
              {filter || (breakdown.total === 1 ? unit : unit + "s")}
            </div>
          </div>
          <div
            className="severity-legend"
            role="group"
            aria-label="Filter activity by severity"
          >
            {severities.map((level) => (
              <button
                key={level}
                aria-pressed={filter === level}
                data-level={level}
                disabled={!counts[level]}
                onClick={() => setFilter(filter === level ? null : level)}
              >
                <span />
                {level}
                <strong>{breakdown[level]}</strong>
              </button>
            ))}
          </div>
        </div>
      </article>
    </section>
  );
}
