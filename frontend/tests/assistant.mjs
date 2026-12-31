import test from "node:test";
import assert from "node:assert/strict";
import { routeMessage, smallTalkFallback } from "../src/lib/assistant.ts";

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

test("natural small talk routes to chat without overriding safety or pending confirmations", () => {
  for (const phrase of [
    "good morning",
    "how are you",
    "thanks Sam",
    "who are you",
    "I am feeling stressed",
    "cant sleep well tonight",
    "nice to meet you",
    "goodbye",
  ]) {
    assert.equal(routeMessage(phrase, "symptoms"), "chat", phrase);
  }
  assert.equal(routeMessage("good morning I have chest pain", "symptoms"), "urgent");
  assert.equal(routeMessage("no", "symptoms", true), "symptoms");
  assert.equal(routeMessage("mild", "symptoms", true), "symptoms");
  assert.ok(smallTalkFallback("good morning").toLowerCase().includes("good morning"));
  assert.ok(smallTalkFallback("thanks").toLowerCase().includes("welcome"));
});
