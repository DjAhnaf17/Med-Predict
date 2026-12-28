import { NextRequest, NextResponse } from "next/server";

export interface OnlineMealItem {
  id: string;
  title: string;
  category: string;
  area: string;
  image: string;
  instructions: string;
  ingredients: string[];
  sourceUrl: string | null;
}

const CATEGORY_MAP: Record<string, string> = {
  Vegetarian: "Vegetarian",
  Vegan: "Vegan",
  Breakfast: "Breakfast",
  Seafood: "Seafood",
  Chicken: "Chicken",
  Side: "Side",
};

const FALLBACK_MEALS: OnlineMealItem[] = [
  {
    id: "local-idli-sambar",
    title: "Idli & Vegetable Sambar",
    category: "Breakfast",
    area: "South Indian",
    image: "/images/meal-0.webp",
    instructions: "Steam fermented rice-lentil cakes and serve warm with spiced drumstick and lentil sambar.",
    ingredients: ["rice", "urad dal", "toor dal", "vegetables", "tamarind"],
    sourceUrl: null,
  },
  {
    id: "local-millet-khichdi",
    title: "Millet & Moong Dal Khichdi",
    category: "Vegetarian",
    area: "Indian",
    image: "/images/meal-1.webp",
    instructions: "Simmer foxtail millet, yellow moong dal, turmeric, and seasonal vegetables until soft.",
    ingredients: ["millet", "moong dal", "carrot", "spinach", "cumin"],
    sourceUrl: null,
  },
  {
    id: "local-chilla",
    title: "Moong Dal Chilla Bowl",
    category: "Breakfast",
    area: "North Indian",
    image: "/images/meal-2.webp",
    instructions: "Blend soaked moong dal with ginger and cook thin savoury crepes with chopped herbs.",
    ingredients: ["moong dal", "ginger", "tomato", "coriander", "olive oil"],
    sourceUrl: null,
  },
  {
    id: "local-grilled-plate",
    title: "Balanced Clinic Plate",
    category: "Vegetarian",
    area: "General",
    image: "/images/meal-3.webp",
    instructions: "Fill half the plate with leafy greens, one quarter with whole grains, and one quarter with lean protein.",
    ingredients: ["brown rice", "greens", "chickpeas", "cucumber", "lemon"],
    sourceUrl: null,
  },
  {
    id: "local-tofu-bowl",
    title: "Herbed Tofu & Greens Bowl",
    category: "Vegan",
    area: "General",
    image: "/images/meal-4.webp",
    instructions: "Lightly sear cubed tofu with cumin and garlic, then serve over warm grains and steamed greens.",
    ingredients: ["tofu", "spinach", "brown rice", "garlic", "olive oil"],
    sourceUrl: null,
  },
  {
    id: "local-oats-fruit",
    title: "Oats, Seeds & Fresh Fruit",
    category: "Breakfast",
    area: "General",
    image: "/images/meal-5.webp",
    instructions: "Simmer rolled oats until creamy and top with seasonal fruit and unsalted pumpkin seeds.",
    ingredients: ["oats", "banana", "berries", "pumpkin seeds", "cinnamon"],
    sourceUrl: null,
  },
];

function extractIngredients(meal: Record<string, unknown>): string[] {
  const out: string[] = [];
  for (let i = 1; i <= 12; i++) {
    const val = meal[`strIngredient${i}`];
    if (typeof val === "string" && val.trim()) {
      out.push(val.trim().toLowerCase());
    }
  }
  return out;
}

export async function GET(request: NextRequest) {
  const params = request.nextUrl.searchParams;
  const rawCategory = params.get("category") ?? "Vegetarian";
  const category = CATEGORY_MAP[rawCategory] ?? "Vegetarian";
  const area = (params.get("area") ?? "").trim();
  const avoid = (params.get("avoid") ?? "")
    .toLowerCase()
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  try {
    const endpoint =
      area && /^[a-zA-Z\s]+$/.test(area)
        ? `https://www.themealdb.com/api/json/v1/1/filter.php?a=${encodeURIComponent(area)}`
        : `https://www.themealdb.com/api/json/v1/1/filter.php?c=${encodeURIComponent(category)}`;

    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 5000);
    const listRes = await fetch(endpoint, {
      signal: ctrl.signal,
      next: { revalidate: 3600 },
    });
    clearTimeout(timer);

    if (!listRes.ok) {
      return NextResponse.json({
        source: "local_fallback",
        meals: FALLBACK_MEALS,
      });
    }

    const listJson = (await listRes.json()) as {
      meals?: Array<{ idMeal: string; strMeal: string; strMealThumb: string }>;
    };
    const candidates = (listJson.meals ?? []).slice(0, 8);
    if (candidates.length === 0) {
      return NextResponse.json({
        source: "local_fallback",
        meals: FALLBACK_MEALS,
      });
    }

    // Fetch details for up to 6 meals in parallel (cached 1h by Next.js fetch cache)
    const detailed = await Promise.all(
      candidates.slice(0, 6).map(async (item) => {
        try {
          const dCtrl = new AbortController();
          const dTimer = setTimeout(() => dCtrl.abort(), 4000);
          const dRes = await fetch(
            `https://www.themealdb.com/api/json/v1/1/lookup.php?i=${encodeURIComponent(item.idMeal)}`,
            { signal: dCtrl.signal, next: { revalidate: 3600 } }
          );
          clearTimeout(dTimer);
          if (!dRes.ok) return null;
          const dJson = (await dRes.json()) as {
            meals?: Array<Record<string, unknown>>;
          };
          const m = dJson.meals?.[0];
          if (!m) return null;
          const ingredients = extractIngredients(m);
          if (
            avoid.length > 0 &&
            avoid.some((av) => ingredients.some((ing) => ing.includes(av)))
          ) {
            return null;
          }
          const instructionsRaw = String(m.strInstructions ?? "").trim();
          const shortInstr =
            instructionsRaw.length > 210
              ? instructionsRaw.slice(0, 207).trimEnd() + "…"
              : instructionsRaw;

          return {
            id: String(m.idMeal ?? item.idMeal),
            title: String(m.strMeal ?? item.strMeal),
            category: String(m.strCategory ?? category),
            area: String(m.strArea ?? (area || "Global")),
            image: String(m.strMealThumb ?? item.strMealThumb),
            instructions: shortInstr,
            ingredients,
            sourceUrl:
              typeof m.strSource === "string" && /^https?:\/\//i.test(m.strSource)
                ? m.strSource
                : null,
          } satisfies OnlineMealItem;
        } catch {
          return null;
        }
      })
    );

    const meals = detailed.filter((m): m is OnlineMealItem => Boolean(m));
    if (meals.length === 0) {
      return NextResponse.json({
        source: "local_fallback",
        meals: FALLBACK_MEALS,
      });
    }

    return NextResponse.json({
      source: "themealdb",
      meals,
    });
  } catch {
    return NextResponse.json({
      source: "local_fallback",
      meals: FALLBACK_MEALS,
    });
  }
}
