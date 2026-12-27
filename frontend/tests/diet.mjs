import assert from "node:assert/strict";
import { test } from "node:test";
import { planMeals, requiresReview, ingredients } from "../src/lib/diet.ts";

const prefs = { style: "Vegan", quick: true, avoid: ["banana"] };
test("meal constraints are maintained across swaps and shopping", () => {
  const { plan } = planMeals("Plan my day", prefs);
  assert.equal(Object.keys(plan).length, 4);
  for (const m of Object.values(plan)) {
    assert.ok(
      m.minutes <= 15 &&
        m.style === "Vegan" &&
        !m.ingredients.includes("banana"),
    );
  }
  const swapped = planMeals("Swap lunch", prefs, plan);
  assert.notEqual(swapped.plan.Lunch.title, plan.Lunch.title);
  assert.equal(swapped.plan.Dinner, plan.Dinner);
  const list = planMeals("What should I buy?", prefs, swapped.plan).list;
  assert.ok(list.includes("whole wheat roti"));
  assert.equal(new Set(list).size, list.length);
  assert.equal(list.includes("banana"), false);
});
test("intent matching and conversation state", () => {
  const dinner = planMeals("What can I eat tonight?", prefs);
  assert.ok(dinner.plan.Dinner);
  assert.notEqual(
    planMeals("another", prefs, dinner.plan, dinner.last).plan.Dinner.title,
    dinner.plan.Dinner.title,
  );
  assert.deepEqual(planMeals("lunch without lentils", prefs).plan, {});
  assert.deepEqual(
    planMeals("breakfast", { ...prefs, avoid: ingredients }).plan,
    {},
  );
});
test("medical diet, emergency and profile boundaries", () => {
  const { plan } = planMeals("Lunch", prefs);
  for (const message of [
    "diabetes lunch",
    "food allergies",
    "chest pain",
    "a 400 calorie diet",
    "pregnancy diet",
  ])
    assert.deepEqual(planMeals(message, prefs, plan).plan, {});
  assert.match(planMeals("cannot breathe", prefs).reply, /emergency/);
  assert.equal(
    requiresReview({
      allergies: "[]",
      preExistingConditions: "[]",
      dateOfBirth: null,
    }),
    false,
  );
  assert.equal(requiresReview({ allergies: '["nuts"]' }), true);
  assert.equal(requiresReview({ allergies: "malformed" }), true);
  assert.equal(requiresReview({ dateOfBirth: new Date().toISOString() }), true);
});
