"use client";
import Image from "next/image";
import { GroceryList } from "./GroceryList";
import {
  Printer,
  ArrowRightLeft,
  Heart,
  GlassWater,
  Minus,
  Plus,
} from "lucide-react";
import { useState, useRef, type FormEvent } from "react";
import {
  cuisines,
  patterns,
  weeklyDiet,
  profileDefaults,
  prioritize,
  limit,
  type DietInput,
  type HealthProfile,
} from "@/lib/weekly-diet";

const headers = [
  "Day",
  "Early morning",
  "Breakfast",
  "Mid-morning snack",
  "Lunch",
  "Evening snack",
  "Dinner",
];
const sources = [
  [
    "CDC meal planning",
    "https://www.cdc.gov/diabetes/healthy-eating/diabetes-meal-planning.html",
  ],
  ["NHLBI DASH", "https://www.nhlbi.nih.gov/health/dash-eating-plan"],
  [
    "NHS hydration",
    "https://www.nhs.uk/live-well/eat-well/food-guidelines-and-food-labels/water-drinks-nutrition/",
  ],
  ["Metformin", "https://www.nhs.uk/medicines/metformin/"],
  ["Amlodipine", "https://www.nhs.uk/medicines/amlodipine/"],
];
const primary = "rounded-xl px-4 py-3 bg-[#1246c8] font-semibold text-white";
function Items({ title, items }: { title: string; items: string[] }) {
  return (
    <section>
      <h4 className="font-semibold mb-1">{title}</h4>
      <ul className="list-disc pl-5 space-y-1">
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </section>
  );
}
export default function WeeklyDiet({
  profile,
  onRows,
}: {
  profile: HealthProfile;
  onRows: (rows?: string[][]) => void;
}) {
  const [step, go] = useState(0);
  const [rows, show] = useState<string[][]>([]);
  const confirmation = useRef<HTMLInputElement>(null);
  const top = useRef<HTMLHeadingElement>(null);
  function move(n: number) {
    go(n);
    requestAnimationFrame(() => top.current?.focus());
  }
  const saved = profileDefaults(profile);
  const [input, setInput] = useState<DietInput>();
  const result = input && weeklyDiet(input, profile);
  function edit() {
    setInput(undefined);
    show([]);
    onRows();
  }
  function generate(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    for (const control of e.currentTarget.querySelectorAll<
      HTMLInputElement | HTMLSelectElement
    >(
      ":scope > fieldset:not([hidden]) input,:scope > fieldset:not([hidden]) select",
    )) {
      if (!control.reportValidity()) return;
    }
    if (step < 2) {
      move(step + 1);
      return;
    }
    const data = new FormData(e.currentTarget);
    const get = (key: string) => String(data.get(key) || "").trim();
    const next = {
      age: Number(get("age")),
      sex: get("sex"),
      height: get("height"),
      weight: get("weight"),
      conditions: get("conditions"),
      allergies: get("allergies"),
      medicines: get("medicines"),
      labs: get("labs"),
      pattern: get("pattern") as DietInput["pattern"],
      cuisine: get("cuisine") as DietInput["cuisine"],
      activity: get("activity"),
      budget: data.has("budget"),
      restrictions: get("restrictions") !== "no",
    };
    setInput(next);
    const generated = weeklyDiet(next, profile);
    if (confirmation.current) confirmation.current.checked = false;
    show(generated.rows ?? []);
    onRows(generated.rows);
    move(generated.rows ? 0 : 1);
  }
  return (
    <section className="weekly min-w-0 space-y-4 text-sm leading-6 text-slate-800">
      <h3 className="meal-head" tabIndex={-1} ref={top}>
        <span>
          <small>Personal diet</small>
          {result?.rows
            ? "Your 7-day food chart"
            : ["About you", "Health and medicines", "Your food preferences"][
                step
              ]}
        </span>
        <Image src="/images/meal-3.webp" alt="" width={104} height={104} />
      </h3>
      <form
        noValidate
        onSubmit={generate}
        hidden={!!result?.rows}
        onChange={(e) => {
          if (
            e.nativeEvent.target !== confirmation.current &&
            confirmation.current
          )
            confirmation.current.checked = false;
          edit();
        }}
        className="space-y-4"
      >
        <div className="meal-progress">
          <span>Step {step + 1} of 3</span>
          <progress
            value={step + 1}
            max={3}
            aria-label="Diet profile progress"
          />
        </div>
        <fieldset hidden={step !== 0}>
          <p>
            For adults. Check your saved details. New answers stay in this tab
            until you leave the planner. Enter any changes here, even if you
            mentioned them in chat.
          </p>
          <div className="grid gap-3 sm:grid-cols-2 [&_input]:w-full [&_select]:w-full [&_input]:rounded-xl [&_select]:rounded-xl [&_input]:border [&_select]:border [&_input]:border-slate-300 [&_select]:border-slate-300 [&_input]:p-2.5 [&_select]:p-2.5">
            <label>
              Age in years
              <input
                name="age"
                type="number"
                required
                min={1}
                max={120}
                defaultValue={
                  saved.age !== null && Number.isFinite(saved.age)
                    ? saved.age
                    : ""
                }
                readOnly={saved.age !== null && Number.isFinite(saved.age)}
              />
            </label>
            <label>
              Gender (optional)
              <input name="sex" maxLength={50} defaultValue={saved.sex} />
            </label>
            <label>
              Height in cm (optional)
              <input type="number" name="height" step="0.1" min="1" max="300" />
            </label>
            <label>
              Weight in kg (optional)
              <input type="number" name="weight" min="1" max="700" step="0.1" />
            </label>
          </div>
        </fieldset>
        <fieldset hidden={step !== 1}>
          <div className="grid gap-3 sm:grid-cols-2 [&_input]:w-full [&_select]:w-full [&_input]:rounded-xl [&_select]:rounded-xl [&_input]:border [&_select]:border [&_input]:border-slate-300 [&_select]:border-slate-300 [&_input]:p-2.5 [&_select]:p-2.5">
            <label>
              All health conditions
              <input
                name="conditions"
                required
                maxLength={400}
                defaultValue={saved.conditions}
                placeholder="List each or type None"
              />
            </label>
            <label>
              Food allergies or intolerances
              <input
                name="allergies"
                required
                maxLength={400}
                defaultValue={saved.allergies}
                placeholder="List each or type None"
              />
            </label>
            <label>
              Lab results (optional)
              <input
                name="labs"
                maxLength={300}
                placeholder="For your clinician to review"
              />
            </label>
            <label>
              Medicines (optional)
              <input
                name="medicines"
                maxLength={400}
                placeholder="Separate names with commas"
              />
            </label>
            <label>
              Any special restrictions?{" "}
              <select name="restrictions" required>
                <option value="">Choose one</option>
                <option value="yes">Yes or unsure</option>
                <option value="no">No</option>
              </select>
            </label>
          </div>
          <p>
            Restrictions include a prescribed diet, fluid or mineral limits,
            kidney disease, pregnancy, breastfeeding, eating disorder care or
            recent unexplained weight change.
          </p>
          <p>
            Separate entries with commas. This version covers type 2 diabetes,
            hypertension, high cholesterol and lactose intolerance. It checks
            metformin and amlodipine. Other conditions, food allergies or
            medicines need professional review. Saved conditions and allergies
            stay in the safety check.
          </p>
        </fieldset>
        <fieldset hidden={step !== 2}>
          <div className="grid gap-3 sm:grid-cols-2 [&_input]:w-full [&_select]:w-full [&_input]:rounded-xl [&_select]:rounded-xl [&_input]:border [&_select]:border [&_input]:border-slate-300 [&_select]:border-slate-300 [&_input]:p-2.5 [&_select]:p-2.5">
            <label>
              Eating pattern
              <select required name="pattern">
                <option value="">Choose a pattern</option>
                {patterns.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
            <label>
              Cuisine
              <select required name="cuisine">
                <option value="">Choose a cuisine</option>
                {cuisines.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
            <label>
              Activity
              <select name="activity" required>
                <option value="">Choose activity</option>
                {[
                  "Sedentary",
                  "Lightly active",
                  "Moderately active",
                  "Very active",
                ].map((a) => (
                  <option key={a}>{a}</option>
                ))}
              </select>
            </label>
          </div>
          <label className="flex gap-2">
            <input name="budget" type="checkbox" />
            Prefer low-cost home cooking and repeat ingredients
          </label>
          <label className="flex gap-2">
            <input ref={confirmation} type="checkbox" required />
            I’ve checked my profile, medicines and restrictions above.
          </label>
        </fieldset>
        <div className="flex gap-4 items-center">
          {step > 0 && (
            <button
              type="button"
              className="min-h-11 font-semibold"
              onClick={() => move(step - 1)}
            >
              Back
            </button>
          )}
          <button type="submit" className={primary}>
            {step < 2 ? "Continue" : "Create my food chart"}
          </button>
        </div>
        {result?.error && (
          <p role="alert" className="rounded-xl bg-amber-50 p-3">
            {result.error}
          </p>
        )}
      </form>
      {input && result?.rows && (
        <>
          <div className="flex items-center justify-between gap-3">
            <strong>
              {input.cuisine} · {input.pattern}
            </strong>
            <button
              type="button"
              className="font-semibold text-blue-700 underline"
              onClick={() => {
                edit();
                move(0);
              }}
            >
              Edit details
            </button>
          </div>
          <MealCalendar
            rows={rows}
            update={(next) => {
              show(next);
              onRows(next);
            }}
          />
          <details className="break-words no-print">
            <summary className="cursor-pointer">
              Profile for clinician review
            </summary>
            <p>
              {[
                input.age + " years",
                input.sex,
                input.height && input.height + " cm",
                input.weight && input.weight + " kg",
                input.activity,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
            <p>Conditions — {input.conditions}</p>
            <p>Allergies and intolerances — {input.allergies}</p>
            <p>Lab results — {input.labs || "Not provided"}</p>
            <p>Medicines — {input.medicines || "Not provided"}</p>
          </details>
          <p>Ask “Day 3 lunch” in the chat for a quick portion lookup.</p>
          <Items title="Your food goals" items={result.goals} />
          <p className="rounded-xl bg-blue-50 p-3">
            These are example portions, not a calorie prescription. Body
            measurements and labs are for review only. Adjust portions with your
            clinician. One cup is about 240 ml. Measure cooked foods. Make rotis
            about 15 cm across. Snacks are optional unless your care plan
            specifies them.
          </p>
          <p>
            Cook with a little unsaturated oil. Use unsweetened drinks and
            unsalted ingredients.{" "}
            {input.budget &&
              "Use seasonal produce and batch-cook pulses to save time and money."}
          </p>
          <div
            className="week-table overflow-x-auto rounded-xl border border-slate-200"
            tabIndex={0}
            role="region"
            aria-label="Weekly menu"
          >
            <table className="block w-full sm:table sm:min-w-[900px] text-left text-sm leading-5">
              <thead className="hidden sm:table-header-group bg-blue-50">
                <tr>
                  {headers.map((h) => (
                    <th key={h} scope="col" className="p-3">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="block sm:table-row-group">
                {rows.map(([day, ...meals]) => (
                  <tr
                    key={day}
                    className="block sm:table-row align-top even:bg-slate-50"
                  >
                    <th
                      scope="row"
                      className="block sm:table-cell whitespace-nowrap p-3 text-blue-800 bg-blue-50"
                    >
                      {day}
                    </th>
                    {meals.map((meal, i) => (
                      <td
                        key={headers[i + 1]}
                        className="block sm:table-cell border-t border-slate-100 p-3"
                      >
                        <span className="block sm:hidden font-semibold">
                          {headers[i + 1]}
                        </span>
                        {meal}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="grid gap-5 sm:grid-cols-2">
            <Items title="Foods to prioritize" items={prioritize} />
            <Items title="Foods to limit" items={limit} />
          </div>
          <h4 className="font-semibold">Fluids and daily routine</h4>
          <p>
            Use water as your main drink. A general guide is 6–8 cups of fluid
            across the day, including the morning cup. Follow any prescribed
            limit instead.{" "}
            {input.activity.includes("Moderately") ||
            input.activity === "Very active"
              ? "You may need more on active or hot days. Carry water and discuss extra fuel for longer sessions."
              : "Keep water nearby and take short movement breaks if comfortable."}{" "}
            Eat slowly, at regular times, and follow the meal schedule agreed
            with your care team.
          </p>
          <Items title="Medicines and food" items={result.interactions} />
          <div className="flex flex-wrap gap-3">
            {sources.map(([label, url]) => (
              <a
                key={url}
                className="text-blue-700 underline"
                href={url}
                target="_blank"
                rel="noreferrer"
              >
                {label}
              </a>
            ))}
          </div>
          <p className="rounded-xl bg-amber-50 p-3">
            Review this menu with your doctor or registered dietitian before
            making major changes, especially if you take medication. Never
            change a dose based on this chart.
          </p>
        </>
      )}
    </section>
  );
}

const weekdays = [
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
  "Sunday",
];
function MealCalendar({
  rows,
  update,
}: {
  rows: string[][];
  update: (next: string[][]) => void;
}) {
  const [day, select] = useState(() => (new Date().getDay() + 6) % 7);
  const start = useRef<number | null>(null);
  const today = (new Date().getDay() + 6) % 7;
  const [completed, setCompleted] = useState<string[]>([]);
  const [favorites, setFavorites] = useState<string[]>([]);
  const [water, setWater] = useState(() => rows.map(() => 0));
  const count = completed.filter((key) => key.startsWith(day + "-")).length;
  function logWater(delta: number) {
    setWater((prev) =>
      prev.map((cups, index) =>
        day === index ? Math.max(0, cups + delta) : cups,
      ),
    );
  }
  function toggle(items: string[], key: string) {
    return items.includes(key)
      ? items.filter((item) => item !== key)
      : [...items, key];
  }
  function swapTarget(column: number) {
    if (completed.includes(day + "-" + column)) return;
    return Array.from({ length: 6 }, (_, i) => (day + i + 1) % 7).find(
      (i) =>
        !completed.includes(i + "-" + column) &&
        rows[i][column] !== rows[day][column],
    );
  }
  function swap(column: number) {
    const other = swapTarget(column);
    if (other === undefined) return;
    const next = rows.map((row) => row.slice());
    [next[other][column], next[day][column]] = [
      next[day][column],
      next[other][column],
    ];
    update(next);
  }
  return (
    <div className="no-print space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <strong aria-live="polite">
          {weekdays[day]} {day === today ? "· Today" : ""}
        </strong>
        <button className="sub-action" onClick={() => window.print()}>
          <Printer size={17} />
          Print or save PDF
        </button>
      </div>
      <div role="group" aria-label="Meal days" className="meal-days">
        {weekdays.map((name, i) => (
          <button
            type="button"
            key={name}
            aria-label={name}
            aria-pressed={i === day}
            onClick={() => select(i)}
          >
            {name.slice(0, 3)}
          </button>
        ))}
      </div>
      <div className="meal-tracker">
        <div>
          <strong>
            {count} of {rows[day].length - 1} entries logged
          </strong>
          <progress
            aria-label="Daily entries logged"
            value={count}
            max={rows[day].length - 1}
          />
          <small>
            {completed.length} logged this week · Snacks are optional
          </small>
        </div>
        <div>
          <strong>
            <GlassWater size={17} />
            Water log
          </strong>
          <div className="water-control">
            <button
              aria-label="Remove a cup"
              disabled={!water[day]}
              onClick={() => logWater(-1)}
            >
              <Minus size={16} />
            </button>
            <output>
              {water[day]} {water[day] === 1 ? "cup" : "cups"}
            </output>
            <button aria-label="Add a cup" onClick={() => logWater(1)}>
              <Plus size={16} />
            </button>
          </div>
        </div>
      </div>
      <p className="text-xs">
        Logs and favorites stay in this open plan. Leaving the planner or
        editing your profile clears them. Log all water separately, including
        the morning cup.
      </p>
      {favorites.length > 0 && (
        <details className="surface p-4">
          <summary className="font-semibold">
            Favorite meals · {favorites.length}
          </summary>
          <ul className="list-disc pl-5">
            {favorites.map((meal) => (
              <li key={meal}>{meal}</li>
            ))}
          </ul>
        </details>
      )}
      <p className="text-xs">
        Example servings · Pictures illustrate meal types. Follow the written
        portions and your clinician’s guidance. Swapping exchanges two days
        within this menu.
      </p>
      <div
        className="meal-cards"
        key={day}
        onTouchStart={(e) => {
          start.current = e.touches[0].clientX;
        }}
        onTouchEnd={(e) => {
          if (start.current === null) return;
          const d = e.changedTouches[0].clientX - start.current;
          if (Math.abs(d) > 80) select((day + (d > 0 ? 6 : 1)) % 7);
          start.current = null;
        }}
      >
        {rows[day].slice(1).map((meal, i) => {
          const alternative = swapTarget(i + 1);
          const key = day + "-" + (i + 1);
          return (
            <article className="surface" key={headers[i + 1]}>
              <Image
                src={"/images/meal-" + i + ".webp"}
                width={416}
                height={416}
                alt=""
              />
              <div>
                <strong>{headers[i + 1]}</strong>
                <p>{meal}</p>
                <div className="meal-feedback">
                  <label>
                    <input
                      type="checkbox"
                      aria-label={"Log " + headers[i + 1]}
                      checked={completed.includes(key)}
                      onChange={() => setCompleted(toggle(completed, key))}
                    />{" "}
                    {completed.includes(key) ? "Logged" : "Log entry"}
                  </label>
                  {i !== 0 && (
                    <button
                      aria-label={"Favorite " + headers[i + 1]}
                      aria-pressed={favorites.includes(meal)}
                      onClick={() => setFavorites(toggle(favorites, meal))}
                    >
                      <Heart
                        size={19}
                        fill={
                          favorites.includes(meal) ? "currentColor" : "none"
                        }
                      />
                    </button>
                  )}
                </div>
                {alternative !== undefined && (
                  <details>
                    <summary>Alternative</summary>
                    <p>{rows[alternative][i + 1]}</p>
                    <button className="sub-action" onClick={() => swap(i + 1)}>
                      <ArrowRightLeft size={15} />
                      Swap with {weekdays[alternative]}
                    </button>
                  </details>
                )}
              </div>
            </article>
          );
        })}
      </div>
      <GroceryList rows={rows} />
    </div>
  );
}
