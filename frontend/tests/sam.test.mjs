import { startDictation } from "../src/lib/dictation.ts";
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { languages, translate } from "../src/lib/sam.ts";
import { routeMessage } from "../src/lib/assistant.ts";

test("all Sam previews contain playable WAV greetings", async () => {
  assert.deepEqual(Object.keys(languages), [
    "English",
    "Hindi",
    "Urdu",
    "Tamil",
  ]);
  for (const name of Object.keys(languages)) {
    const bytes = await readFile(
      new URL("../public/sam/" + name + ".wav", import.meta.url),
    );
    assert.equal(bytes.toString("ascii", 0, 4), "RIFF");
    assert.equal(bytes.toString("ascii", 8, 12), "WAVE");
    assert.ok(bytes.length > 48000);
  }
});

test("native greetings and short follow-ups match the existing chat routes", async () => {
  for (const greeting of ["नमस्ते।", "வணக்கம்!", "السلام علیکم۔"]) {
    assert.equal(
      routeMessage(await translate(greeting, "English"), "symptoms"),
      "help",
    );
  }
  for (const reply of ["नहीं", "இல்லை", "نہیں"]) {
    assert.equal(await translate(reply, "English"), "no");
  }
  for (const lang of ["Hindi", "Urdu", "Tamil"]) {
    assert.equal(
      await translate(languages.English.help, lang),
      languages[lang].help,
    );
  }
});

test("failed translation does not pass an untranslated message into the symptom agent", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () => new Response(null, { status: 503 }),
  );
  await assert.rejects(translate("कृपया मेरी मदद करें", "English"));
});

function simulate(t, locale = "en-IN", draft = "") {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const sessions = [];
  const messages = [];
  const drafts = [];
  const controller = new AbortController();
  class Mic {
    start() {
      sessions.push(this);
    }
    result(...words) {
      this.onresult({ results: words.map((transcript) => [{ transcript }]) });
    }
    stop() {
      this.stopping = true;
    }
    abort() {
      this.aborted = true;
    }
  }
  const stop = startDictation(
    Mic,
    locale,
    draft,
    controller.signal,
    (text) => drafts.push(text),
    (message) => messages.push(message),
  );
  return { sessions, messages, drafts, controller, stop };
}

test("dictation revises partial words and keeps all phrases through Stop", (t) => {
  const { sessions, drafts, messages, stop } = simulate(t, "en-IN", "Today");
  const [mic] = sessions;
  assert.ok(mic.continuous && mic.interimResults);
  mic.result("I");
  mic.result("I have a");
  mic.result("I have a cough", "and");
  stop();
  assert.ok(mic.stopping);
  mic.result("I have a cough", "and a fever");
  mic.onend();
  t.mock.timers.tick(2000);
  assert.equal(drafts.at(-1), "Today I have a cough and a fever");
  assert.equal(messages.length, 1);
  assert.equal(sessions.length, 1);
});

test("dictation resumes across browser pauses and Stop prevents another restart", (t) => {
  const { sessions, drafts, stop } = simulate(t, "ur-IN");
  sessions[0].result("مجھے");
  sessions[0].onend();
  t.mock.timers.tick(250);
  assert.equal(sessions[1].lang, "ur-IN");
  sessions[0].result("stale");
  sessions[1].result("بخار ہے");
  sessions[1].onend();
  stop();
  t.mock.timers.tick(1000);
  assert.equal(sessions.length, 2);
  assert.deepEqual(drafts, ["مجھے", "مجھے بخار ہے"]);
});

test("closing the panel cancels listening and ignores late results", (t) => {
  const { sessions, controller, drafts } = simulate(t);
  controller.abort();
  sessions[0].result("ignored");
  sessions[0].onend();
  t.mock.timers.tick(500);
  assert.ok(sessions[0].aborted);
  assert.deepEqual(drafts, []);
  assert.equal(sessions.length, 1);
});

test("permission denial never retries", (t) => {
  const { sessions, messages } = simulate(t);
  sessions[0].onerror({ error: "not-allowed" });
  sessions[0].onend();
  t.mock.timers.tick(1000);
  assert.equal(sessions.length, 1);
  assert.match(messages[0], /Allow microphone/);
});

test("brief silence resumes but prolonged silence releases the microphone", (t) => {
  const { sessions, messages } = simulate(t);
  for (let i = 0; i < 3; i++) {
    sessions[i].onerror({ error: "no-speech" });
    sessions[i].onend();
    t.mock.timers.tick(500);
  }
  assert.equal(sessions.length, 3);
  assert.equal(messages.length, 1);
});
