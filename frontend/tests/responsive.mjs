// Uses only disposable test sessions created by care.mjs.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright-core");
export default async function responsive({ base, patient, doc, admin }) {
  assert.equal(base, "http://127.0.0.1:35981");
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const failures = [];
  try {
    for (const [actor, name, path] of [
      [null, "home", "/"],
      [null, "patient-login", "/login"],
      [null, "patient-register", "/register"],
      [null, "doctor-login", "/doctor/login"],
      [null, "doctor-register", "/doctor/register"],
      [patient, "patient", "/dashboard"],
      [doc, "doctor", "/doctor"],
      [admin, "admin", "/admin"],
    ]) {
      const page = await browser.newPage({ reducedMotion: "reduce" });
      page.on("pageerror", (e) =>
        failures.push([name, e.message.slice(0, 80)]),
      );
      await page.route("**/*", (route) =>
        route.request().url().startsWith(base) ||
        !route.request().url().startsWith("http")
          ? route.continue()
          : route.abort(),
      );
      if (actor) {
        const [key, value] = actor.cookie.split("=");
        await page.context().addCookies([{ name: key, value, url: base }]);
      }
      await page.goto(base + path);
      await page.locator("main h1").first().waitFor();
      await page.evaluate(() => document.fonts.ready);
      for (const [width, height] of [
        [320, 568],
        [360, 800],
        [375, 812],
        [390, 844],
        [393, 852],
        [430, 932],
        [768, 1024],
        [820, 1180],
        [1024, 768],
        [1024, 1366],
        [1280, 720],
        [1366, 768],
        [1440, 900],
        [1536, 864],
        [1920, 1080],
        [2560, 1440],
      ]) {
        await page.setViewportSize({ width, height });
        await page.waitForTimeout(180);
        const overflow = await page.evaluate(() =>
          Array.from(
            document.querySelectorAll(
              "main,header,nav,section,button,a,input,select",
            ),
          )
            .filter((el) => {
              const box = el.getBoundingClientRect();
              if (
                !box.width ||
                el.closest(
                  ".overflow-x-auto,.overflow-auto,[hidden],.maplibregl-marker,.leaflet-marker-icon",
                )
              )
                return false;
              return box.right > innerWidth + 2 || box.left < -2;
            })
            .map(
              (el) => el.tagName + "." + el.className.toString().slice(0, 30),
            )
            .slice(0, 4),
        );
        const excess = await page.evaluate(
          () => document.documentElement.scrollWidth - innerWidth,
        );
        if (excess > 1)
          failures.push([name, width, height, "page overflow", excess]);
        if (overflow.length) failures.push([name, width, overflow]);
        if (process.env.CARE_SCREENSHOTS)
          await page.screenshot({
            path:
              process.env.CARE_SCREENSHOTS +
              "/" +
              name +
              "-" +
              width +
              "x" +
              height +
              ".png",
            fullPage: !actor && name !== "home",
          });
      }
      if (actor) {
        const toggle = page.getByRole("button", { name: "Toggle sidebar" });
        await toggle.click();
        assert.equal(await toggle.getAttribute("aria-expanded"), "false");
        await toggle.click();
      }
      if (process.env.CARE_AXE)
        await page.addScriptTag({
          path: require.resolve("axe-core/axe.min.js"),
        });
      for (const mode of name !== "home" ? ["light", "dark"] : ["light"]) {
        if (mode === "dark") {
          await page.getByRole("button", { name: "Use dark theme" }).click();
          await page.getByRole("button", { name: "Use light theme" }).waitFor();
          if (process.env.CARE_SCREENSHOTS)
            await page.screenshot({
              path: process.env.CARE_SCREENSHOTS + "/" + name + "-dark.png",
            });
        }
        if (!process.env.CARE_AXE) continue;
        const issues = await page.evaluate(async () =>
          (
            await window.axe.run(document, {
              runOnly: {
                type: "tag",
                values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"],
              },
            })
          ).violations.map((v) => [v.id, v.nodes.length, v.nodes[0].target]),
        );
        if (issues.length) failures.push([name, mode, issues]);
      }
      if (name === "patient") await checkMobileDashboard(page);
      await page.close();
    }
    assert.deepEqual(failures, []);
    console.log(
      "PASS — 16 viewport sizes across home, authentication, patient, doctor and admin pages",
    );
  } finally {
    await browser.close();
  }
}


// care.mjs supplies a saved check for today. Exercise both charts from a phone.
async function checkMobileDashboard(page) {
  await page.setViewportSize({ width: 390, height: 844 });
  const activity = page.getByRole("region", { name: "Health activity" });
  const bars = activity.locator(".activity-bars button");
  for (const days of [90, 7]) {
    await activity.getByLabel(days + "D, last " + days + " days").click();
    assert.equal(await bars.count(), days === 7 ? 7 : 6);
  }
  await bars.last().press("Enter");
  assert.equal(await bars.last().getAttribute("aria-pressed"), "true");
  const severity = activity.locator(".severity-legend button:enabled").first();
  await severity.click();
  assert.equal(await severity.getAttribute("aria-pressed"), "true");
  await activity.getByRole("button", { name: "Reset" }).click();
  assert.equal(await bars.last().getAttribute("aria-pressed"), "false");
  assert.equal(await severity.getAttribute("aria-pressed"), "false");

  await page.getByLabel("Open navigation menu").click();
  const menu = page.getByRole("dialog", { name: "Navigation" });
  await menu.getByRole("button", { name: /Install app/ }).click();
  await page.getByRole("dialog", { name: "Install Med-Predict" }).waitFor();
  await page.keyboard.press("Escape");
  await menu.getByRole("button", { name: "Personal Diet" }).click();
  await page.locator("main h1").filter({ hasText: "Personal Diet" }).waitFor();
  await page.locator(".bottom-bar").getByRole("button", { name: "Home" }).click();
  await activity.waitFor();
}
