// Small, local TF-IDF nearest-neighbor classifier. Only the selected tool
// chooses food, from a closed catalogue with explicit ingredient lists.
export const periods = ["Breakfast", "Lunch", "Dinner", "Snack"] as const;
type Period = (typeof periods)[number];
type Style = "Vegan" | "Vegetarian" | "Any";
export type Meal = {
  title: string;
  ingredients: string[];
  minutes: number;
  style: Style;
  prep: string;
  image: string;
};
export type Plan = Partial<Record<Period, Meal>>;
export type Preferences = { style: Style; quick: boolean; avoid: string[] };
const meal = (
  title: string,
  minutes: number,
  parts: string,
  prep: string,
  style: Style = "Vegan",
  image = "/images/meal-3.webp",
): Meal => ({
  title,
  minutes,
  ingredients: parts.split(", "),
  prep,
  style,
  image,
});
const menu: Record<Period, Meal[]> = {
  Breakfast: [
    meal(
      "Banana oats",
      10,
      "oats, banana, cinnamon",
      "Simmer oats in water. Top with banana slices and cinnamon.",
      "Vegan",
      "/images/meal-5.webp",
    ),
    meal(
      "Chickpea breakfast bowl",
      10,
      "cooked chickpeas, tomato, cucumber, lemon",
      "Dice the vegetables and toss with chickpeas and lemon juice.",
      "Vegan",
      "/images/meal-3.webp",
    ),
    meal(
      "Idli and vegetable sambar",
      15,
      "idli, cooked lentils, carrot, tomato",
      "Steam or warm soft idlis and serve alongside light vegetable lentil sambar.",
      "Vegan",
      "/images/meal-0.webp",
    ),
    meal(
      "Pea poha",
      20,
      "flattened rice, cooked peas, carrot, olive oil, lemon",
      "Rinse the rice flakes. Soften grated carrot in the oil, then stir in peas and flakes. Heat through and add lemon.",
      "Vegan",
      "/images/meal-2.webp",
    ),
    meal(
      "Berry yogurt pot",
      5,
      "plain yogurt, berries, oats",
      "Layer the yogurt with berries and oats.",
      "Vegetarian",
      "/images/meal-5.webp",
    ),
    meal(
      "Moong dal chilla",
      15,
      "moong dal, tomato, ginger, olive oil",
      "Spread thin soaked-moong batter onto a warm pan and serve with chopped tomato.",
      "Vegan",
      "/images/meal-2.webp",
    ),
    meal(
      "Egg & spinach toast",
      10,
      "eggs, whole wheat roti, spinach, tomato",
      "Scramble eggs with wilted spinach and serve over warmed wholegrain toast or roti.",
      "Any",
      "/images/meal-3.webp",
    ),
  ],
  Lunch: [
    meal(
      "Lemon dal and rice",
      15,
      "cooked lentils, cooked brown rice, spinach, lemon",
      "Heat lentils with spinach until steaming. Serve over hot rice and squeeze lemon on top.",
      "Vegan",
      "/images/meal-1.webp",
    ),
    meal(
      "Chickpea roti rolls",
      10,
      "whole wheat roti, cooked chickpeas, cucumber, carrot",
      "Mash chickpeas, add shredded vegetables and roll inside warmed roti.",
      "Vegan",
      "/images/meal-2.webp",
    ),
    meal(
      "Curd rice and cucumber",
      10,
      "plain yogurt, cooked brown rice, cucumber, carrot",
      "Fold chilled plain yogurt into soft cooked rice with grated cucumber and carrot.",
      "Vegetarian",
      "/images/meal-0.webp",
    ),
    meal(
      "Paneer millet bowl",
      20,
      "paneer, cooked millet, tomato, spinach",
      "Warm paneer with chopped tomato and spinach. Fold into hot millet.",
      "Vegetarian",
      "/images/meal-3.webp",
    ),
    meal(
      "Rajma brown rice bowl",
      20,
      "cooked black beans, cooked brown rice, tomato, cumin",
      "Simmer beans with crushed tomato and cumin, then serve warm over brown rice.",
      "Vegan",
      "/images/meal-1.webp",
    ),
    meal(
      "Chicken rice salad",
      15,
      "cooked chicken, cooked brown rice, cucumber, tomato, lemon",
      "Combine diced cooked chicken, rice and vegetables. Dress with lemon juice.",
      "Any",
      "/images/meal-3.webp",
    ),
    meal(
      "Tofu & greens stir bowl",
      15,
      "tofu, cooked millet, spinach, carrot, olive oil",
      "Sauté cubed tofu with carrot and spinach; serve over warm cooked millet.",
      "Vegan",
      "/images/meal-4.webp",
    ),
  ],
  Dinner: [
    meal(
      "Spinach bean skillet",
      15,
      "cooked black beans, spinach, tomato, olive oil",
      "Soften tomato in oil, then add beans and spinach. Heat through.",
      "Vegan",
      "/images/meal-4.webp",
    ),
    meal(
      "Millet khichdi",
      30,
      "cooked millet, cooked lentils, carrot, cumin",
      "Simmer with water until the carrot is tender and the grains are soft.",
      "Vegan",
      "/images/meal-1.webp",
    ),
    meal(
      "Vegetable oats soup bowl",
      15,
      "oats, carrot, cooked peas, spinach, cumin",
      "Simmer oats and vegetables in light broth seasoned with cumin.",
      "Vegan",
      "/images/meal-1.webp",
    ),
    meal(
      "Tofu vegetable rice",
      15,
      "tofu, cooked brown rice, cooked peas, olive oil",
      "Brown cubed tofu in oil. Add rice and peas, then heat through.",
      "Vegan",
      "/images/meal-4.webp",
    ),
    meal(
      "Ragi dosa & lentil soup",
      20,
      "cooked lentils, carrot, tomato, olive oil",
      "Pair crisp thin finger-millet dosa with warm vegetable lentil soup.",
      "Vegan",
      "/images/meal-0.webp",
    ),
    meal(
      "Paneer spinach wrap",
      15,
      "paneer, whole wheat roti, spinach, cucumber",
      "Warm crumbled paneer with spinach and wrap inside soft whole wheat roti.",
      "Vegetarian",
      "/images/meal-2.webp",
    ),
    meal(
      "Chicken and greens",
      15,
      "cooked chicken, spinach, cooked millet, olive oil",
      "Warm the cooked chicken and spinach in oil. Serve with hot millet.",
      "Any",
      "/images/meal-3.webp",
    ),
  ],
  Snack: [
    meal(
      "Apple and cinnamon",
      5,
      "apple, cinnamon",
      "Slice the apple and dust with cinnamon.",
      "Vegan",
      "/images/meal-5.webp",
    ),
    meal(
      "Cucumber chaat",
      5,
      "cucumber, cooked chickpeas, cumin, lemon",
      "Mix cubed cucumber with chickpeas, cumin and lemon juice.",
      "Vegan",
      "/images/meal-3.webp",
    ),
    meal(
      "Banana berry cup",
      5,
      "banana, berries",
      "Slice the banana and toss with berries.",
      "Vegan",
      "/images/meal-5.webp",
    ),
    meal(
      "Roasted chana & tomato",
      5,
      "cooked chickpeas, tomato, lemon, cumin",
      "Toss crunchy roasted chana with diced tomato, cumin, and fresh lemon.",
      "Vegan",
      "/images/meal-2.webp",
    ),
    meal(
      "Yogurt & cucumber dip",
      5,
      "plain yogurt, cucumber, cumin",
      "Stir grated cucumber and toasted cumin into cool plain yogurt.",
      "Vegetarian",
      "/images/meal-0.webp",
    ),
  ],
};
export const ingredients = [
  ...new Set(
    Object.values(menu)
      .flat()
      .flatMap((m) => m.ingredients),
  ),
].sort();
type Intent = Period | "plan" | "list" | "swap";
const samples: Record<Intent, string[]> = {
  Breakfast: ["breakfast", "morning meal", "ideas for breakfast"],
  Lunch: ["lunch", "midday meal", "lunch box ideas"],
  Dinner: ["dinner", "evening meal", "supper", "what can i eat tonight"],
  Snack: ["snacks", "snack", "something to nibble", "between meals"],
  plan: [
    "plan",
    "day",
    "one day meal plan",
    "full day",
    "food ideas",
    "diet",
    "what should i eat today",
    "suggest meals",
  ],
  list: [
    "shopping list",
    "groceries",
    "grocery list",
    "what should i buy",
    "ingredients",
    "shopping",
  ],
  swap: [
    "swap",
    "replace",
    "another",
    "different",
    "something else",
    "change",
    "alternative",
  ],
};
const tokens = (s: string): string[] => s.toLowerCase().match(/[a-z]+/g) ?? [];
const docs = (Object.keys(samples) as Intent[]).flatMap((label) =>
  samples[label].map((s) => ({ label, words: new Set(tokens(s)) })),
);
const vocabulary = new Set(docs.flatMap((d) => [...d.words]));
const weights = new Map(
  [...vocabulary].map((w) => [
    w,
    Math.log(1 + docs.length / docs.filter((d) => d.words.has(w)).length) ** 2,
  ]),
);
const mass = (words: string[]) =>
  words.reduce((s, w) => s + (weights.get(w) ?? 0), 0);
function classify(words: string[]) {
  const query = [...new Set(words.filter((w) => vocabulary.has(w)))];
  if (!query.length) return;
  const best = docs
    .map(({ label, words }) => ({
      label,
      score:
        mass(query.filter((w) => words.has(w))) /
        Math.sqrt(mass(query) * mass([...words])),
    }))
    .sort((a, b) => b.score - a.score)[0];
  return best.score >= 0.45 ? best.label : undefined;
}
export function planMeals(
  message: string,
  prefs: Preferences,
  previous: Plan = {},
  last?: Period,
) {
  const stay = (reply: string) => ({
    reply,
    plan: previous,
    last,
    list: [] as string[],
  });
  const text = message.toLowerCase();
  if (
    /chest pain|can't breathe|cannot breathe|trouble breathing|throat swelling|anaphylaxis|shortness of breath/.test(
      text,
    )
  )
    return {
      ...stay(
        "If this could be an emergency, contact local emergency services now. Do not wait for meal advice.",
      ),
      plan: {},
    };
  if (
    /allerg|intoleran|pregnan|diabet|kidney|insulin|dose|medication|calori|weight|fasting|starv|disorder|baby|child|infant|disease|treatment|blood|pressure|symptom|pain|glucose|cancer|thyroid/.test(
      text,
    )
  )
    return {
      ...stay(
        "This planner cannot assess medical needs, allergies or calorie targets. Ask a registered dietitian or your clinician for a personal plan.",
      ),
      plan: {},
    };
  const words = tokens(text);
  if (
    words.some(
      (w) =>
        !vocabulary.has(w) &&
        !"a an the me my for please want make give show suggest can could you is some to like try get new instead of need this that have next and do eat i ideas"
          .split(" ")
          .includes(w),
    ) ||
    /[^a-z\s?.,!'’-]/i.test(text)
  )
    return stay(
      "I couldn’t match every detail. Set food preferences and exclusions in Preferences, then ask for breakfast, lunch, dinner, a snack or a day plan.",
    );
  const swap = words.some((w) =>
    [
      "swap",
      "replace",
      "another",
      "different",
      "change",
      "alternative",
      "else",
    ].includes(w),
  );
  const requested = periods.filter(
    (p) =>
      words.includes(p.toLowerCase()) ||
      (p === "Snack" && words.includes("snacks")),
  );
  const intent = classify(words);
  if (intent === "list") {
    const list = [
      ...new Set(Object.values(previous).flatMap((m) => m.ingredients)),
    ].sort();
    return {
      ...stay(
        list.length
          ? "Here’s what to shop for from your current meals."
          : "Choose a meal first and I’ll make the list.",
      ),
      list,
    };
  }
  if (!intent && !requested.length)
    return stay("Try “Plan my day”, “Lunch ideas” or “Shopping list”.");
  const change = swap || intent === "swap";
  const target = requested.length
    ? requested
    : change
      ? last
        ? [last]
        : []
      : intent === "plan"
        ? periods
        : periods.filter((p) => p === intent);
  if (!target.length)
    return stay("Which meal should I change? Try “Swap lunch”.");
  const plan = { ...previous };
  const missing: string[] = [];
  const relaxedTime: string[] = [];
  for (const slot of target) {
    let choices = menu[slot].filter(
      (m) =>
        (prefs.style === "Any" ||
          m.style === "Vegan" ||
          prefs.style === m.style) &&
        (!prefs.quick || m.minutes <= 15) &&
        m.ingredients.every((i) => !prefs.avoid.includes(i)),
    );
    // Smart fallback: if <=15m + exclusions yields nothing, relax time limit while keeping all exclusions.
    if (!choices.length && prefs.quick) {
      choices = menu[slot].filter(
        (m) =>
          (prefs.style === "Any" ||
            m.style === "Vegan" ||
            prefs.style === m.style) &&
          m.ingredients.every((i) => !prefs.avoid.includes(i)),
      );
      if (choices.length) relaxedTime.push(slot);
    }
    const current = choices.findIndex((m) => m.title === previous[slot]?.title);
    if (!choices.length || (current >= 0 && choices.length === 1)) {
      missing.push(slot);
      if (!choices.length) delete plan[slot];
      continue;
    }
    plan[slot] = choices[(current + 1) % choices.length];
  }
  return {
    plan,
    last: target.length === 1 ? target[0] : undefined,
    list: [] as string[],
    reply: missing.length
      ? "No additional match for " +
        missing.join(", ") +
        ". I kept your exclusions."
      : relaxedTime.length
        ? "No ≤15 min match for " +
          relaxedTime.join(", ") +
          ", so here’s the closest safe option keeping all exclusions."
        : target.length === 1
          ? "Here’s a " + target[0].toLowerCase() + " idea."
          : "Here are meal ideas for your day. Swap a dish or ask for a shopping list.",
  };
}

export function requiresReview(
  profile: {
    allergies: string | null;
    preExistingConditions: string | null;
    dateOfBirth: string | null;
  } | null,
) {
  if (!profile) return false;
  for (const field of [profile.allergies, profile.preExistingConditions]) {
    if (!field) continue;
    try {
      const items = JSON.parse(field);
      if (!Array.isArray(items) || items.length) return true;
    } catch {
      return true;
    }
  }
  if (profile.dateOfBirth) {
    const adult = new Date(profile.dateOfBirth);
    adult.setUTCFullYear(adult.getUTCFullYear() + 18);
    if (!Number.isFinite(+adult) || adult.getTime() > Date.now()) return true;
  }
  return false;
}
