"use client";
import { useState, type FormEvent } from "react";
import {
  ArrowRight,
  ArrowRightLeft,
  Clock3,
  Leaf,
  ShoppingBasket,
  SlidersHorizontal,
  Utensils,
} from "lucide-react";
import {
  ingredients,
  periods,
  planMeals,
  requiresReview,
  type Preferences,
} from "@/lib/diet";
import type { DashboardUser } from "./DashboardClient";

const card =
  "rounded-2xl border border-slate-200 bg-white p-4 sm:p-5 shadow-sm min-w-0";
const chip =
  "min-h-11 px-3 text-sm rounded-xl font-semibold inline-flex items-center justify-center gap-2 bg-blue-50 text-[#1246c8] hover:bg-blue-100";
const initial: Preferences = { style: "Vegetarian", quick: false, avoid: [] };
function Sources() {
  return (
    <footer className="space-y-1 text-xs text-slate-600 leading-5">
      <p>
        Meal ideas use a small local recipe list. Prep times assume cooked
        staples. Check labels and preparation for allergens. No portions,
        calories or nutritional completeness are calculated.
      </p>
      <p>
        General guidance ·{" "}
        <a
          className="underline"
          href="https://www.who.int/news-room/fact-sheets/detail/healthy-diet"
          target="_blank"
          rel="noreferrer"
        >
          WHO healthy diet
        </a>{" "}
        ·{" "}
        <a
          className="underline"
          href="https://www.fda.gov/food/food-labeling-nutrition/food-allergies"
          target="_blank"
          rel="noreferrer"
        >
          FDA food allergies
        </a>
      </p>
    </footer>
  );
}
export default function DietPanel({
  profile,
}: {
  profile: DashboardUser["patientProfile"];
}) {
  const [prefs, setPrefs] = useState<Preferences>(initial);
  const [ready, confirm] = useState(false);
  const [text, edit] = useState("");
  const [result, set] = useState<ReturnType<typeof planMeals>>();
  const [prompt, asked] = useState("");
  const [show, options] = useState(false);
  const [checked, mark] = useState<string[]>([]);
  function update(next: Preferences) {
    setPrefs(next);
    set(undefined);
    asked("");
    mark([]);
  }
  function ask(question: string) {
    if (!question.trim() || !ready) return;
    asked(question);
    set(planMeals(question, prefs, result?.plan, result?.last));
    edit("");
    mark([]);
  }
  function submit(e: FormEvent) {
    e.preventDefault();
    ask(text);
  }
  if (requiresReview(profile))
    return (
      <section className={card + " space-y-4"}>
        <h2 className="font-semibold text-lg">Diet assistant</h2>
        <p>
          Meal suggestions are paused because your profile indicates a medical
          condition, an allergy, an age under 18 or details that need review.
          Please ask a registered dietitian or your clinician for an individual
          plan.
        </p>
        <Sources />
      </section>
    );
  const preferences = (
    <div className={card + " space-y-4"}>
      <h3 className="font-semibold flex items-center gap-2">
        <SlidersHorizontal size={17} /> Preferences
      </h3>
      <label className="block text-sm">
        Eating pattern
        <select
          className="block mt-1 w-full border rounded-xl bg-white border-slate-300 p-3"
          value={prefs.style}
          onChange={(e) =>
            update({ ...prefs, style: e.target.value as Preferences["style"] })
          }
        >
          <option>Vegetarian</option>
          <option>Vegan</option>
          <option value="Any">Include chicken</option>
        </select>
      </label>
      <label className="flex items-center gap-2 text-sm min-h-11">
        <input
          type="checkbox"
          checked={prefs.quick}
          onChange={(e) => update({ ...prefs, quick: e.target.checked })}
        />
        15 minutes or less
      </label>
      <label className="block text-sm">
        Skip ingredients
        <select
          value=""
          className="block mt-1 w-full rounded-xl bg-white border border-slate-300 p-3"
          onChange={(e) => {
            if (e.target.value)
              update({ ...prefs, avoid: [...prefs.avoid, e.target.value] });
          }}
        >
          <option value="">Choose an ingredient</option>
          {ingredients
            .filter((i) => !prefs.avoid.includes(i))
            .map((i) => (
              <option key={i}>{i}</option>
            ))}
        </select>
      </label>
      <div className="flex flex-wrap gap-1">
        {prefs.avoid.map((i) => (
          <button
            key={i}
            className={chip}
            aria-label={"Allow " + i}
            onClick={() =>
              update({ ...prefs, avoid: prefs.avoid.filter((x) => x !== i) })
            }
          >
            {i} ×
          </button>
        ))}
      </div>
      <p className="text-xs leading-5 text-slate-600">
        Changes clear the current plan. Filters cover listed ingredients only
        and cannot guarantee allergy safety.
      </p>
      <button
        className="font-medium text-blue-700 min-h-11 text-sm"
        onClick={() => {
          update(initial);
          confirm(false);
          edit("");
        }}
      >
        Reset session
      </button>
    </div>
  );
  return (
    <section className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_17rem] text-slate-900 items-start">
      <div className="space-y-4 min-w-0">
        <div className={card + " space-y-3"}>
          <div className="flex gap-3 items-center">
            <span className="p-3 bg-emerald-50 text-emerald-800 rounded-2xl">
              <Leaf />
            </span>
            <div>
              <h2 className="font-semibold text-lg">What’s on the menu?</h2>
              <p className="text-xs text-slate-600">
                On-device meal planner · General adult food ideas
              </p>
            </div>
          </div>
          <p className="text-sm text-slate-600">
            Choose a meal, swap a dish or build a shopping list. I match short
            English requests locally. This session ends when you leave the
            planner.
          </p>
          <button
            className={chip + " lg:hidden"}
            aria-expanded={show}
            onClick={() => options(!show)}
          >
            <SlidersHorizontal size={16} />
            {prefs.style} · Preferences
          </button>
          {show && <div className="lg:hidden">{preferences}</div>}
          <label className="flex items-start gap-2 p-3 rounded-xl bg-amber-50 text-sm text-amber-950">
            <input
              className="mt-1"
              type="checkbox"
              checked={ready}
              onChange={(e) => {
                confirm(e.target.checked);
                set(undefined);
                asked("");
              }}
            />
            I’m an adult without food allergies or a medical diet requirement.
            These ideas are for general meal planning.
          </label>
          {ready && (
            <div className="flex flex-wrap gap-2">
              {["Plan my day", "Breakfast", "Lunch", "Dinner", "Snack"].map(
                (q) => (
                  <button key={q} className={chip} onClick={() => ask(q)}>
                    {q}
                  </button>
                ),
              )}
            </div>
          )}
        </div>
        {result && (
          <div className="space-y-3">
            <p className="ml-auto w-fit max-w-[90%] wrap-anywhere rounded-2xl bg-[#1246c8] px-4 py-2 text-white text-sm">
              {prompt}
            </p>
            <p role="status" className="text-sm">
              {result.reply}
            </p>
            {periods.map((p) => {
              const meal = result.plan[p];
              return meal ? (
                <article key={p} className={card + " space-y-2"}>
                  <div className="flex items-center gap-2 text-xs text-slate-600">
                    <Utensils size={15} />
                    {p}
                    <Clock3 size={15} className="ml-auto" />
                    {meal.minutes} min
                  </div>
                  <div className="flex items-center gap-2 justify-between">
                    <h3 className="text-lg font-semibold">{meal.title}</h3>
                    <button
                      aria-label={"Swap " + p}
                      className={chip}
                      onClick={() => ask("Swap " + p)}
                    >
                      <ArrowRightLeft size={16} />
                      Swap
                    </button>
                  </div>
                  <p className="text-sm text-slate-600">
                    {meal.ingredients.join(" · ")}
                  </p>
                  <p className="text-sm">{meal.prep}</p>
                </article>
              ) : null;
            })}
            {result.list.length ? (
              <div className={card}>
                <h3 className="font-semibold">Shopping list</h3>
                {result.list.map((i) => (
                  <label
                    key={i}
                    className="flex min-h-11 gap-2 items-center text-sm"
                  >
                    <input
                      checked={checked.includes(i)}
                      onChange={(e) =>
                        mark(
                          e.target.checked
                            ? [...checked, i]
                            : checked.filter((x) => x !== i),
                        )
                      }
                      type="checkbox"
                    />
                    {i}
                  </label>
                ))}
              </div>
            ) : (
              Object.keys(result.plan).length > 0 && (
                <button className={chip} onClick={() => ask("Shopping list")}>
                  <ShoppingBasket size={16} />
                  Shopping list
                </button>
              )
            )}
          </div>
        )}
        {ready && (
          <form
            onSubmit={submit}
            className="sticky bottom-2 p-2 bg-white shadow-md rounded-2xl flex gap-2 border border-slate-200"
          >
            <input
              aria-label="Ask about meals"
              placeholder="Try “Swap lunch”"
              maxLength={250}
              className="min-w-0 flex-1 px-2 text-sm"
              value={text}
              onChange={(e) => edit(e.target.value)}
            />
            <button
              disabled={!text.trim()}
              aria-label="Send food request"
              className="rounded-xl size-11 grid place-items-center bg-[#1246c8] disabled:opacity-50 text-white"
            >
              <ArrowRight size={18} />
            </button>
          </form>
        )}
        <Sources />
      </div>
      <aside className="hidden lg:block">{preferences}</aside>
    </section>
  );
}
