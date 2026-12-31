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
