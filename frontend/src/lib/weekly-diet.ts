export type HealthProfile = {
  dateOfBirth: string | null;
  sex: string | null;
  preExistingConditions: string | null;
  allergies: string | null;
} | null;

export function profileDefaults(profile: HealthProfile) {
  function read(raw?: string | null) {
    if (!raw) return "";
    try {
      const values = JSON.parse(raw);
      if (
        Array.isArray(values) &&
        values.every((v) => typeof v === "string" && v.trim())
      )
        return values.join(", ");
    } catch {}
    return "Needs review";
  }
  const born = profile?.dateOfBirth ? new Date(profile.dateOfBirth) : null;
  const now = new Date();
  let age = born ? now.getUTCFullYear() - born.getUTCFullYear() : null;
  if (
    born &&
    age !== null &&
    new Date(
      Date.UTC(now.getUTCFullYear(), born.getUTCMonth(), born.getUTCDate()),
    ) > now
  )
    age--;
  return {
    age,
    sex: profile?.sex || "",
    conditions: read(profile?.preExistingConditions),
    allergies: read(profile?.allergies),
  };
}
export const cuisines = ["South Indian", "North Indian", "General"] as const;
export const patterns = [
  "Vegetarian",
  "Vegan",
  "Eggetarian",
  "Non-vegetarian",
] as const;
export type DietInput = {
  age: number;
  sex: string;
  height: string;
  weight: string;
  conditions: string;
  allergies: string;
  labs: string;
  medicines: string;
  cuisine: (typeof cuisines)[number];
  pattern: (typeof patterns)[number];
  activity: string;
  budget: boolean;
  restrictions: boolean;
};
const breakfasts = {
  "South Indian": [
    "2 small idlis + ¾ cup sambar",
    "1 medium pesarattu + ½ cup tomatoes",
    "¾ cup vegetable upma + ½ cup chana",
    "1 small ragi dosa + ¾ cup sambar",
    "¾ cup vegetable pongal + ½ cup beans",
    "1 medium adai + ½ cup vegetables",
    "2 small millet idlis + ¾ cup sambar",
  ],
  "North Indian": [
    "2 small besan chillas + ½ cup cucumber",
    "¾ cup vegetable dalia + ½ cup lentils",
    "1 small stuffed methi roti + ½ cup chana",
    "2 small moong chillas + tomato chutney (1 tbsp)",
    "¾ cup vegetable poha + ½ cup peas",
    "1 small roti + ¾ cup masoor dal",
    "¾ cup vegetable oats + ½ cup chana",
  ],
  General: [
    "¾ cup oats + ½ cup fortified soy milk",
    "1 slice wholegrain toast + ½ cup beans",
    "¾ cup vegetable oats + ½ cup peas",
    "1 wholegrain wrap + ½ cup chickpeas",
    "¾ cup oats + 1 tbsp seeds + ½ cup soy milk",
    "1 slice wholegrain toast + ½ cup tofu",
    "¾ cup barley porridge + ½ cup soy milk",
  ],
};
const greens = [
  "green beans and carrots",
  "cabbage and peppers",
  "okra and tomato",
  "spinach and peppers",
  "cauliflower and beans",
  "cucumber and tomato",
  "carrots and cabbage",
];
const pulses = [
  "moong dal",
  "chickpeas",
  "masoor dal",
  "black-eyed peas",
  "rajma",
  "split peas",
  "lentils",
];
const fruit = [
  "1 small apple",
  "1 small guava",
  "¾ cup papaya",
  "1 small orange",
  "1 small pear",
  "½ banana",
  "1 cup melon",
];
const extras = [
  "¼ cup unsalted roasted chana",
  "½ cup steamed sprouts",
  "1 cup cucumber + 2 tbsp hummus",
  "2 tbsp unsalted pumpkin seeds",
  "½ cup cooked chana",
  "1 cup carrots + 2 tbsp hummus",
  "¼ cup roasted gram",
];
const split = (text: string) =>
  text
    .toLowerCase()
    .split(/[,;\n]+/)
    .map((v) => v.trim())
    .filter(Boolean);
export function weeklyDiet(input: DietInput, profile: HealthProfile) {
  const saved = profileDefaults(profile);
  const conditions = split([saved.conditions, input.conditions].join(","));
  const allergies = split([saved.allergies, input.allergies].join(","));
  const meds = split(input.medicines);
  const none = /^(none|nil|no known allergies|no known conditions)$/;
  const diabetes = /^(type 2 diabetes( mellitus)?|t2dm|diabetes type 2|diabetes|high blood sugar|sugar)$/;
  const bp = /^(hypertension|high blood pressure|bp|high bp)$/;
  const cholesterol =
    /^(high ldl( cholesterol)?|high cholesterol|hyperlipidemia|cholesterol)$/;
  const generalSafe =
    /^(migraine|headache|asthma|bronchial asthma|gerd|acidity|acid reflux|thyroid|hypothyroidism|hyperthyroidism|cold|common cold|fatigue|vitamin d|vitamin d deficiency|anemia|arthritis|pcos|back pain)$/;
  const pause =
    "Please ask a registered dietitian or your doctor to set safe portions and check your restrictions before using a weekly menu.";
  if (
    !Number.isInteger(input.age) ||
    input.age < 18 ||
    input.age > 120 ||
    (saved.age !== null &&
      (!Number.isFinite(saved.age) ||
        saved.age < 18 ||
        saved.age !== input.age))
  )
    return {
      error:
        "This planner needs a verified adult age consistent with the profile. " +
        pause,
    };
  if (
    !split(input.conditions).length ||
    !split(input.allergies).length ||
    input.restrictions !== false ||
    conditions.some(
      (c) =>
        !none.test(c) &&
        !diabetes.test(c) &&
        !bp.test(c) &&
        !cholesterol.test(c) &&
        !generalSafe.test(c),
    ) ||
    allergies.some(
      (a) => !none.test(a) && !/^lactose intoleran(ce|t)$/.test(a),
    ) ||
    /\b(kidney|dialysis|ckd|egfr|potassium|pregnan\w*|renal|fluid restriction|eating disorder|heart failure|allerg\w*)\b/i.test(
      input.labs,
    )
  )
    return { error: pause };
  if (
    meds.some(
      (m) =>
        !none.test(m) &&
        !/^(metformin|amlodipine)( (xr|er))?( \d+(\.\d+)? ?mg)?$/.test(m),
    )
  )
    return {
      error:
        "This medicine list needs a pharmacist’s interaction check. " + pause,
    };
  const sugar = conditions.some((c) => diabetes.test(c));
  const pressure = conditions.some((c) => bp.test(c));
  const lipids = conditions.some((c) => cholesterol.test(c));
  const goals = [
    "Fill half a 9-inch plate with non-starchy vegetables, one quarter with protein and one quarter with grains or other starches.",
  ];
  if (sugar)
    goals.push(
      "For type 2 diabetes, spread carbohydrate foods across regular meals. Beans and fruit count too. Use your clinician’s carbohydrate target.",
    );
  if (pressure)
    goals.push(
      "For blood pressure, cook with little salt. Use lemon, cumin or herbs and follow your clinician’s sodium limit.",
    );
  if (lipids)
    goals.push(
      "For high cholesterol, choose oats, pulses and unsaturated oils in place of butter or ghee.",
    );
  const interactions = [];
  if (meds.some((m) => m.startsWith("metformin")))
    interactions.push(
      "Metformin is usually taken with food. Follow the timing on your prescription.",
    );
  if (meds.some((m) => m.startsWith("amlodipine")))
    interactions.push(
      "With amlodipine, avoid grapefruit and grapefruit juice because they can increase side effects.",
    );
  if (!interactions.length)
    interactions.push(
      "No medications were listed. Ask a pharmacist about interactions if you take any medicines or supplements.",
    );
  function plate(i: number, evening: boolean) {
    const k = (i + (evening ? 3 : 0)) % 7;
    let grain =
      input.cuisine === "South Indian"
        ? k % 2
          ? "¾ cup millet"
          : "¾ cup red rice"
        : input.cuisine === "North Indian"
          ? k % 2
            ? "¾ cup brown rice"
            : "2 small rotis"
          : k % 2
            ? "¾ cup barley"
            : "¾ cup brown rice";
    if (sugar && grain.includes("rotis")) grain = "2 small whole-wheat rotis";
    if (lipids && !evening && i % 2 === 0) grain = "¾ cup oat porridge";
    let protein = "¾ cup " + pulses[k];
    if (evening && i % 2 === 0) {
      if (input.pattern === "Non-vegetarian")
        protein = i % 4 === 0 ? "90 g grilled chicken" : "90 g baked fish";
      if (input.pattern === "Eggetarian") protein = "2 boiled eggs";
      if (
        input.pattern === "Vegetarian" &&
        !input.budget &&
        !allergies.some((a) => a.startsWith("lactose"))
      )
        protein = "75 g low-fat paneer";
      if (input.pattern === "Vegan" && !input.budget) protein = "100 g tofu";
    }
    if (pressure && protein.includes("paneer"))
      protein = "75 g unsalted low-fat paneer";
    return [grain, protein, "1 cup " + greens[k]].join(" + ");
  }
  const rows = fruit.map((snack, i) => [
    "Day " + (i + 1),
    "1 cup water",
    breakfasts[input.cuisine][i],
    snack,
    plate(i, false),
    input.budget ? extras[i % 2] : extras[i],
    plate(i, true),
  ]);
  return { rows, goals, interactions };
}

export const prioritize = [
  "Leafy greens add fibre with little starch.",
  "Okra adds fibre and variety to the vegetable half of the plate.",
  "Lentils provide protein and fibre.",
  "Chickpeas help make meals filling.",
  "Oats supply soluble fibre that supports cholesterol control.",
  "Whole grains provide more fibre than refined grains.",
  "Whole fruit retains fibre lost in juice.",
  "Unsalted seeds provide unsaturated fats without added salt.",
  "Olive or canola oil can replace saturated fats in cooking.",
];
export const limit = [
  "Sugary drinks can raise blood sugar quickly.",
  "Fruit juice delivers sugar with less fibre than whole fruit.",
  "Sweets add concentrated sugar.",
  "Large portions of white rice or white bread can raise blood sugar quickly.",
  "Pickles and papad can contain a lot of salt.",
  "Instant noodles and packaged soups often contain excess sodium.",
  "Deep-fried snacks add large amounts of fat.",
  "Butter and ghee are high in saturated fat, which can raise LDL cholesterol.",
  "Salty sauces can make a sodium limit harder to meet.",
];
