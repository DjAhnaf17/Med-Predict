import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  buildPreVisitBrief,
  computeRecoveryTrend,
  getAllCoveredConditions,
  getCarePlanForCondition,
  getClientFollowUpQuestions,
  getProfileCautions,
} from "../src/lib/wellbeing.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CSV_PATH = path.resolve(__dirname, "../../data/raw/dataset.csv");

test("covers all 41 diseases from dataset.csv with non-generic plans", () => {
  assert.equal(getAllCoveredConditions().length, 41);
  const raw = fs.readFileSync(CSV_PATH, "utf8").trim().split(/\r?\n/).slice(1);
  const diseases = [...new Set(raw.map((line) => line.split(",")[0].trim()))];
  assert.equal(diseases.length, 41);

  for (const disease of diseases) {
    const plan = getCarePlanForCondition(disease);
    assert.ok(plan.doNow.length >= 2, `missing doNow for ${disease}`);
    assert.ok(plan.avoid.length >= 1, `missing avoid for ${disease}`);
    assert.ok(plan.redFlags.length >= 1, `missing redFlags for ${disease}`);
    assert.notEqual(
      plan.summary,
      `General supportive home-care reminders while arranging evaluation with a licensed doctor for ${disease}.`,
      `fell back to generic plan for ${disease}`
    );
  }
});

test("dengue plan warns against NSAIDs", () => {
  const plan = getCarePlanForCondition("Dengue");
  assert.ok(plan.avoid.some((item) => /NSAID|ibuprofen|aspirin/i.test(item)));
});

test("profile cautions personalize for diabetes, allergies, and age", () => {
  const plan = getCarePlanForCondition("Dengue");
  const cautions = getProfileCautions(plan, {
    dateOfBirth: "1950-01-01",
    preExistingConditions: ["Type 2 diabetes"],
    allergies: ["Peanuts"],
  });
  assert.ok(cautions.some((c) => /Age \d+/.test(c)));
  assert.ok(cautions.some((c) => /Diabetes/.test(c)));
  assert.ok(cautions.some((c) => /Peanuts/.test(c)));
});

test("recovery trend detects improving and worsening trajectories", () => {
  const improving = computeRecoveryTrend([
    { id: "1", date: "2026-12-25", createdAt: "2026-12-25T10:00:00Z", discomfort: 7, energy: 3, hydrationGlasses: 5, sleepHours: 6, note: "" },
    { id: "2", date: "2026-12-26", createdAt: "2026-12-26T10:00:00Z", discomfort: 4, energy: 6, hydrationGlasses: 8, sleepHours: 7, note: "" },
  ]);
  assert.equal(improving.status, "improving");

  const worsening = computeRecoveryTrend([
    { id: "1", date: "2026-12-25", createdAt: "2026-12-25T10:00:00Z", discomfort: 3, energy: 7, hydrationGlasses: 8, sleepHours: 7, note: "" },
    { id: "2", date: "2026-12-26", createdAt: "2026-12-26T10:00:00Z", discomfort: 6, energy: 4, hydrationGlasses: 5, sleepHours: 5, note: "" },
  ]);
  assert.equal(worsening.status, "worsening");
});

test("follow-up questions and pre-visit brief work cleanly", () => {
  const qs = getClientFollowUpQuestions(
    [
      { disease: "Dengue", probability: 0.48 },
      { disease: "Malaria", probability: 0.42 },
    ],
    ["high fever"]
  );
  assert.ok(qs.length >= 2);
  const brief = buildPreVisitBrief({
    patientName: "Asha",
    plan: getCarePlanForCondition("Dengue"),
    latestSymptoms: ["high fever", "headache"],
    latestSeverity: "moderate",
    checkIns: [],
    cautions: ["Recorded allergies (Penicillin)"],
  });
  assert.ok(brief.includes("MED-PREDICT PRE-VISIT"));
  assert.ok(brief.includes("Dengue"));
  assert.ok(brief.includes("Penicillin"));
});
