import { shoppingList, displayQuantity } from "../src/lib/meal-list.ts";
import assert from "node:assert/strict";
import test from "node:test";
import {
  cuisines,
  patterns,
  weeklyDiet,
  prioritize,
  limit,
} from "../src/lib/weekly-diet.ts";
import { routeMessage, mealReply } from "../src/lib/assistant.ts";
const standard = {
  age: 45,
  sex: "",
  height: "",
  weight: "",
  conditions: "Type 2 diabetes, Hypertension, High LDL cholesterol",
  allergies: "None",
  medicines: "Metformin 500 mg, Amlodipine",
  labs: "",
  activity: "Lightly active",
  budget: false,
  cuisine: "South Indian",
  pattern: "Vegetarian",
  restrictions: false,
};
test("seven complete days across cuisine, budget and dietary choices", () => {
  for (const cuisine of cuisines)
    for (const pattern of patterns)
      for (const budget of [true, false]) {
        const { rows, goals, interactions } = weeklyDiet(
          { ...standard, cuisine, pattern, budget },
          null,
        );
        assert.equal(rows.length, 7);
        for (const row of rows) {
          assert.equal(row.length, 7);
          for (const cell of row) assert.match(cell, /\d|¼|½|¾/);
        }
        const text = rows.flat().join(" ");
        if (pattern !== "Non-vegetarian")
          assert.doesNotMatch(text, /chicken|fish/);
        if (pattern === "Vegan")
          assert.doesNotMatch(text, /paneer|eggs|curd|yogurt/);
        assert.equal(goals.length, 4);
        assert.equal(interactions.length, 2);
      }
  for (const list of [prioritize, limit])
    assert.ok(list.length >= 8 && list.length <= 10);
});
test("missing data, saved restrictions and unsupported treatment block servings", () => {
  for (const fields of [
    { conditions: "" },
    { conditions: "CKD" },
    { allergies: "peanuts" },
    { restrictions: true },
    { medicines: "insulin" },
    { age: 17 },
    { labs: "eGFR 20" },
  ]) {
    assert.ok(weeklyDiet({ ...standard, ...fields }, null).error);
  }
  for (const profile of [
    { allergies: '["peanut"]' },
    { allergies: "broken" },
    { preExistingConditions: '["kidney disease"]' },
    { dateOfBirth: new Date().toISOString() },
  ])
    assert.ok(weeklyDiet(standard, profile).error);
  const plan = weeklyDiet(
    { ...standard, medicines: "", allergies: "Lactose intolerance" },
    null,
  );
  assert.doesNotMatch(plan.rows.flat().join(" "), /paneer|yogurt|curd/);
  assert.match(plan.interactions[0], /No medications/);
});
test("duration alone does not route symptoms to nutrition", () => {
  for (const text of [
    "7-day food chart",
    "weekly meal plan",
    "how much should I eat",
    "personal diet assistant",
  ])
    assert.equal(routeMessage(text, "symptoms"), "weekly");
  assert.equal(routeMessage("fever for 7 days", "weekly"), "symptoms");
  assert.equal(
    routeMessage("chest pain after my weekly meal", "weekly"),
    "urgent",
  );
});

test("chat serves only the selected chart entry", () => {
  const { rows } = weeklyDiet(standard, null);
  assert.ok(mealReply("Day 3 lunch", rows).includes(rows[2][4]));
  assert.ok(
    mealReply("How much should I eat for dinner on day 7?", rows).includes(
      rows[6][6],
    ),
  );
  for (const q of [
    "Day 9 dinner",
    "Day 5 lunch but I have a food allergy",
    "new plan",
  ])
    assert.doesNotMatch(mealReply(q, rows), /Example serving/);
});

test("common non-restricted conditions generate complete 7-day plans", () => {
  for (const conditions of [
    "diabetes",
    "migraine",
    "thyroid",
    "GERD, acidity",
    "asthma",
    "vitamin D deficiency",
  ]) {
    const out = weeklyDiet(
      { ...standard, conditions, medicines: "None" },
      null,
    );
    assert.ok(Array.isArray(out.rows), `Expected rows for: ${conditions}`);
    assert.equal(out.rows.length, 7);
  }
});

test("reported changes reopen review instead of serving a previous meal", () => {
  for (const phrase of [
    "I have a peanut allergy",
    "I started insulin",
    "I have kidney disease",
  ]) {
    assert.equal(routeMessage(phrase, "meals"), "weekly");
  }
  assert.equal(
    routeMessage("anaphylaxis after eating dinner", "meals"),
    "urgent",
  );
});

test("shopping totals preserve prepared quantities, scale by household and exclude morning water", () => {
  const items = shoppingList(
    [
      ["Day 1", "1 cup water", "¾ cup oats + ½ cup beans", "2 tbsp hummus"],
      ["Day 2", "1 cup water", "½ cup oats + ½ cup beans", "2 tbsp hummus"],
    ],
    2,
  );
  assert.equal(items.length, 3);
  const amounts = Object.fromEntries(
    items.map((i) => [i.name, displayQuantity(i.quantity, i.unit)]),
  );
  assert.deepEqual(amounts, {
    oats: "2.5 cups",
    beans: "2 cups",
    hummus: "8 tbsp",
  });
});
test("meal swaps leave the weekly shopping totals unchanged", () => {
  const { rows } = weeklyDiet(standard, null);
  const before = shoppingList(rows, 1);
  [rows[0][2], rows[1][2]] = [rows[1][2], rows[0][2]];
  assert.deepEqual(
    shoppingList(rows, 1).sort((a, b) => a.key.localeCompare(b.key)),
    before.sort((a, b) => a.key.localeCompare(b.key)),
  );
});
