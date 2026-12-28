import test from "node:test";
import assert from "node:assert/strict";
import { routeMessage } from "../src/lib/assistant.ts";

test("urgent language takes priority over any tool", () => {
  for (const phrase of [
    "chest pain",
    "I can’t breathe",
    "slurred speech",
    "facial_drooping",
    "coughing up blood",
    "severe bleeding",
    "overdose",
    "kill myself",
    "trouble breathing",
    "shortness of breath",
    "blue lips",
    "chest pressure",
    "passed out",
  ]) {
    assert.equal(
      routeMessage("Book a doctor after lunch, " + phrase, "meals"),
      "urgent",
      phrase,
    );
  }
});
test("switch tools and never interpret confirmation as a booking action", () => {
  for (const [text, current, expected] of [
    ["Find a doctor", "meals", "booking"],
    ["I have a fever", "meals", "symptoms"],
    ["Plan my day", "booking", "meals"],
    ["swap lunch", "symptoms", "meals"],
    ["show my appointments", "symptoms", "manage"],
    ["cancel appointment", "booking", "manage"],
    ["share report", "symptoms", "manage"],
    ["yes", "booking", "booking"],
    ["hello", "symptoms", "help"],
  ])
    assert.equal(routeMessage(text, current), expected, text);
  assert.equal(routeMessage("Yes", "symptoms", true), "symptoms");
});
