import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright-core");
export default async function check({ base, doc, patient, admin }) {
  await doc.api("slots", {
    times: Array.from({ length: 6 }, (_, i) =>
      new Date(
        (Math.ceil(Date.now() / 1800000) + 48 + i) * 1800000,
      ).toISOString(),
    ),
    duration: 30,
  });
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    for (const [actor, width, name] of [
      [patient, 390, "patient"],
      [doc, 1360, "doctor"],
      [admin, 1200, "admin"],
    ]) {
      const page = await browser.newPage({ viewport: { width, height: 880 } });
      page.setDefaultTimeout(5500);
      const [key, value] = actor.cookie.split("=");
      await page.context().addCookies([{ name: key, value, url: base }]);
      page.on("pageerror", (e) => console.log(e.message.slice(0, 150)));
      await page.goto(base + (name === "admin" ? "/admin" : "/dashboard"));
      await page.waitForTimeout(1000);
      if (name === "patient") {
        await page.getByLabel("Open navigation menu").click();
        await page
          .getByText("AI Chat", { exact: true })
          .filter({ visible: true })
          .first()
          .click();
        await page.getByRole("button", { name: "Diet assistant" }).click();
        await page.getByRole("checkbox", { name: /adult without/ }).check();
        await page.getByText("Plan my day", { exact: true }).click();
        await page.getByText("Banana oats", { exact: true }).waitFor();
        await page.getByRole("button", { name: "Swap Breakfast" }).click();
        await page
          .getByText("Chickpea breakfast bowl", { exact: true })
          .waitFor();
        await page.getByRole("button", { name: "Shopping list" }).click();
        await page.getByRole("heading", { name: "Shopping list" }).waitFor();
        assert.ok(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        );
        if (process.env.CARE_SCREENSHOTS)
          await page.screenshot({
            path: process.env.CARE_SCREENSHOTS + "/diet.png",
          });
      }
      if (name === "admin") {
        await page
          .getByText(/Doctor verification/)
          .first()
          .click();
        await page.getByText("Revoke", { exact: true }).first().waitFor();
      } else {
        if (width < 640) await page.getByLabel("Open navigation menu").click();
        await page
          .getByText("Appointments", { exact: true })
          .filter({ visible: true })
          .first()
          .click();
        await page
          .getByRole("button", { name: /Messages/ })
          .first()
          .waitFor();
        if (name === "patient") {
          await page.locator('select[name="doctorId"]').selectOption(doc.id);
          await page
            .locator('label:has(input[name="startsAt"])')
            .first()
            .click();
          assert.equal(
            await page.locator('input[name="startsAt"]:checked').count(),
            1,
          );
        }
        if (process.env.CARE_SCREENSHOTS)
          await page.screenshot({
            path: process.env.CARE_SCREENSHOTS + "/" + name + ".png",
          });
        await page
          .getByRole("button", { name: /Messages/ })
          .first()
          .click();
        await page
          .getByText("Synthetic question", { exact: false })
          .first()
          .waitFor();
        if (process.env.CARE_SCREENSHOTS && name === "doctor")
          await page.screenshot({
            path: process.env.CARE_SCREENSHOTS + "/thread.png",
          });
        await page.getByRole("button", { name: "Close", exact: true }).click();
        await page.getByRole("button", { name: /Notifications,/ }).click();
        await page.getByText("Mark all read", { exact: true }).waitFor();
      }
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        name + " page overflow",
      );
      await page.close();
    }
  } finally {
    await browser.close();
  }
}
