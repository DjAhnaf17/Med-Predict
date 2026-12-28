"use client";
import { useEffect, useState } from "react";
import Image from "next/image";
import {
  ArrowRightLeft,
  Clock3,
  ExternalLink,
  Leaf,
  Loader2,
  ShoppingBasket,
  SlidersHorizontal,
  Utensils,
} from "lucide-react";
import type { OnlineMealItem } from "@/app/api/diet/meals/route";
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
export function useDietSession(profile: DashboardUser["patientProfile"]) {
  const [prefs, setPrefs] = useState<Preferences>(initial);
  const [ready, confirm] = useState(false);
  const [queued, queue] = useState("");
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
    if (!question.trim() || requiresReview(profile)) return;
    if (!ready) {
      queue(question);
      return;
    }
    asked(question);
    set(planMeals(question, prefs, result?.plan, result?.last));
    queue("");
    mark([]);
  }
  function approve(value: boolean) {
    confirm(value);
    set(value && queued ? planMeals(queued, prefs) : undefined);
    asked(value ? queued : "");
    queue("");
    mark([]);
  }
  function reset() {
    update(initial);
    approve(false);
    options(false);
  }
  return {
    prefs,
    ready,
    result,
    prompt,
    show,
    options,
    checked,
    mark,
    update,
    ask,
    approve,
    reset,
    blocked: requiresReview(profile),
  };
}
function OnlineMealGallery({
  style,
  avoid,
}: {
  style: Preferences["style"];
  avoid: string[];
}) {
  const defaultCategory =
    style === "Vegan" ? "Vegan" : style === "Any" ? "Chicken" : "Vegetarian";
  const [category, setCategory] = useState(defaultCategory);
  const [meals, setMeals] = useState<OnlineMealItem[]>([]);
  const [source, setSource] = useState<string>("");
  const [loading, setLoading] = useState(true);

  const avoidKey = avoid.join(",");

  useEffect(() => {
    let active = true;
    const params = new URLSearchParams({ category });
    if (avoidKey) params.set("avoid", avoidKey);
    fetch(`/api/diet/meals?${params.toString()}`)
      .then((res) => res.json())
      .then((data) => {
        if (!active) return;
        setMeals(Array.isArray(data.meals) ? data.meals : []);
        setSource(String(data.source ?? ""));
      })
      .catch(() => {
        if (active) setMeals([]);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [category, avoidKey]);

  return (
    <section className={card + " space-y-3"}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-semibold text-[#0f2544]">
            Explore Healthy Meals Online
          </h3>
          <p className="text-xs text-slate-600">
            {source === "themealdb"
              ? "Live recipes & photos via TheMealDB (filtered against your exclusions)"
              : "Curated local meal photography"}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {["Vegetarian", "Vegan", "Breakfast", "Chicken", "Seafood"].map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => {
                setLoading(true);
                setCategory(cat);
              }}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                category === cat
                  ? "bg-[#1246c8] text-white"
                  : "bg-slate-100 text-slate-700 hover:bg-slate-200"
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center gap-2 py-8 text-xs text-slate-500">
          <Loader2 size={15} className="animate-spin text-[#1246c8]" />
          Loading meal ideas…
        </div>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {meals.slice(0, 6).map((m, idx) => (
            <article
              key={m.id}
              className="overflow-hidden rounded-xl border border-slate-200 bg-[#f8fafc] transition hover:border-slate-300"
            >
              <div className="relative aspect-[16/10] w-full overflow-hidden bg-slate-100">
                <Image
                  src={m.image || `/images/meal-${idx % 6}.webp`}
                  alt={m.title}
                  fill
                  sizes="(min-width: 1024px) 220px, (min-width: 640px) 45vw, 100vw"
                  className="object-cover"
                />
              </div>
              <div className="space-y-1.5 p-3">
                <div className="flex items-center justify-between gap-2 text-[10.5px] text-slate-500">
                  <span>{m.category}</span>
                  <span>{m.area}</span>
                </div>
                <h4 className="line-clamp-1 text-xs font-semibold text-[#0f2544]">
                  {m.title}
                </h4>
                <p className="line-clamp-2 text-[11px] leading-relaxed text-slate-600">
                  {m.instructions}
                </p>
                {m.sourceUrl && (
                  <a
                    href={m.sourceUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 pt-0.5 text-[11px] font-medium text-[#1246c8] hover:underline"
                  >
                    Full recipe <ExternalLink size={11} />
                  </a>
                )}
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

export default function DietPanel({
  session,
}: {
  session: ReturnType<typeof useDietSession>;
}) {
  const {
    prefs,
    ready,
    result,
    prompt,
    show,
    options,
    checked,
    mark,
    update,
    ask,
    approve,
    reset,
    blocked,
  } = session;
  if (blocked)
    return (
      <section className={card + " space-y-4"}>
        <h2 className="font-semibold text-lg">Diet assistant</h2>
        <p>
          Quick meal ideas are paused because your profile indicates a medical
          condition, an allergy, an age under 18 or details that need review.
          Please ask a registered dietitian or your clinician for an individual
          plan.
        </p>
        <OnlineMealGallery style={prefs.style} avoid={prefs.avoid} />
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
        onClick={reset}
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
            English requests locally. This session ends when you leave AI Chat.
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
                approve(e.target.checked);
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
                <article
                  key={p}
                  className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm min-w-0 grid sm:grid-cols-[180px_1fr]"
                >
                  <div className="relative aspect-[16/10] w-full bg-slate-100 sm:aspect-auto sm:h-full">
                    <Image
                      src={meal.image}
                      alt={meal.title}
                      fill
                      sizes="(min-width: 640px) 180px, 100vw"
                      className="object-cover"
                    />
                  </div>
                  <div className="p-4 sm:p-5 space-y-2">
                    <div className="flex items-center gap-2 text-xs text-slate-600">
                      <Utensils size={14} />
                      <span>{p}</span>
                      <span className="rounded bg-emerald-50 px-2 py-0.5 text-[10.5px] font-medium text-emerald-700">
                        {meal.style === "Any" ? "Non-veg" : meal.style}
                      </span>
                      <Clock3 size={14} className="ml-auto" />
                      <span>{meal.minutes} min</span>
                    </div>
                    <div className="flex items-center gap-2 justify-between">
                      <h3 className="text-lg font-semibold text-[#0f2544]">
                        {meal.title}
                      </h3>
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
                    <p className="text-sm text-slate-700">{meal.prep}</p>
                  </div>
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
        <OnlineMealGallery style={prefs.style} avoid={prefs.avoid} />
        <Sources />
      </div>
      <aside className="hidden lg:block">{preferences}</aside>
    </section>
  );
}
