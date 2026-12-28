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
      const launch = page.getByRole("button", { name: /Open Sam,/ });
      if (name !== "patient") assert.equal(await launch.count(), 0);
      if (name === "patient") {
        const dialog = page.getByRole("dialog", {
          name: "Sam health companion",
        });
        await launch.click();
        await dialog.getByText("Sam", { exact: true }).waitFor();
        for (const w of [320, 390, 1360]) {
          await page.setViewportSize({ width: w, height: 830 });
          await page.waitForTimeout(250);
          assert.ok(
            await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth + 1),
          );
          if (process.env.CARE_SCREENSHOTS)
            await page.screenshot({
              path: process.env.CARE_SCREENSHOTS + "/sam-" + w + ".png",
            });
        }
        await page.setViewportSize({ width, height: 880 });
        await dialog.getByLabel("Expand panel").click();
        await dialog.getByLabel("Restore panel").click();
        await dialog.getByText("Talk to AI").click();
        const floating = dialog.getByLabel("Message the assistant");
        await floating.fill("hello");
        await floating.press("Enter");
        await dialog
          .getByRole("log")
          .getByText(/I can explore/)
          .waitFor();
        await dialog.getByLabel("Minimize Sam").click();
        await launch.click();
        await dialog
          .getByRole("log")
          .getByText(/I can explore/)
          .waitFor();
        await dialog.getByLabel("Back to Sam actions").click();
        for (const [tool, title] of [
          ["Check my symptoms", "Symptom Check"],
          ["Explain my report", "Lab Scanner"],
          ["View my medications", "Prescriptions"],
          ["Book a doctor", "Appointments"],
          ["Plan my meals", "Personal Diet"],
        ]) {
          await dialog.getByText(tool, { exact: true }).click();
          await page.locator("main h1").filter({ hasText: title }).waitFor();
          await launch.click();
        }
        await page.keyboard.press("Escape");
        console.log("PASS — Sam chat, minimize, resume and all shortcuts");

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
        const ask = async (text) => {
          const box = page.getByLabel("Message the assistant");
          await box.fill(text);
          await box.press("Enter");
        };
        await ask("Make a weekly meal plan");
        await page.getByLabel("Age in years").fill("45");
        const advance = () =>
          page.getByRole("button", { name: "Continue", exact: true }).click();
        await advance();
        await page
          .getByLabel("All health conditions")
          .fill("Type 2 diabetes, hypertension");
        const allergy = page.getByLabel("Food allergies or intolerances");
        await allergy.fill("peanut allergy");
        await page
          .getByLabel("Medicines (optional)")
          .fill("Metformin, amlodipine");
        await page.locator('select[name="restrictions"]').selectOption("no");
        await advance();
        await page.getByLabel("Eating pattern").selectOption("Vegan");
        await page.getByLabel("Cuisine").selectOption("South Indian");
        await page
          .locator('select[name="activity"]')
          .selectOption("Lightly active");

        await page.getByLabel(/checked my profile/).check();
        await page.getByText("Create my food chart").click();
        await page.getByText(/set safe portions/).waitFor();
        assert.equal(await page.locator("tbody tr").count(), 0);
        await allergy.fill("None");
        await advance();
        await page.getByLabel(/checked my profile/).check();
        await page.getByText("Create my food chart").click();
        await page.getByText("Day 7", { exact: true }).waitFor();
        assert.equal(await page.locator("tbody tr").count(), 7);
        await page.getByText(/avoid grapefruit/).waitFor();
        assert.ok(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        );
        await page.getByRole("button", { name: "Monday" }).click();
        await page.getByLabel("Log Breakfast", { exact: true }).check();
        await page.getByLabel("Favorite Breakfast", { exact: true }).click();
        await page.getByLabel("Add a cup").click();
        await page.getByRole("button", { name: "Tuesday" }).click();
        await page
          .locator(".water-control")
          .getByText("0 cups", { exact: true })
          .waitFor();
        await page.getByRole("button", { name: "Monday" }).click();
        await page
          .locator(".water-control")
          .getByText("1 cup", { exact: true })
          .waitFor();
        assert.ok(
          await page.getByLabel("Log Breakfast", { exact: true }).isChecked(),
        );
        await page.getByText(/Favorite meals · 1/).waitFor();
        const tracker = page.locator(".meal-tracker");
        await tracker.evaluate((el) => el.scrollIntoView({ block: "center" }));
        if (process.env.CARE_SCREENSHOTS)
          await page.screenshot({
            path: process.env.CARE_SCREENSHOTS + "/tracking.png",
          });
        assert.equal(
          await page
            .locator(".composer")
            .evaluate((el) => getComputedStyle(el).position),
          "static",
        );
        await page.locator(".grocery-list summary").click();
        await page.getByLabel("Servings per meal").selectOption("2");
        const [download] = await Promise.all([
          page.waitForEvent("download"),
          page.getByText("Download list").click(),
        ]);
        assert.equal(download.suggestedFilename(), "weekly-shopping.txt");
        await ask("What should I eat for lunch on day 3?");
        await page
          .getByRole("log")
          .getByText(/Day 3 lunch · Example serving/)
          .waitFor();
        console.log(
          "PASS — mobile weekly menu, allergy pause and chat portion lookup",
        );
        await ask("I have a peanut allergy");
        await page.getByLabel("Age in years").waitFor();
        assert.equal(await page.locator("tbody tr").count(), 0);
        let writes = 0;
        page.on("request", (req) => {
          if (req.url().endsWith("/api/appointments") && req.method() !== "GET")
            writes++;
        });
        await ask("Book a doctor for chest pain");
        await page.getByText("Urgent warning").waitFor();
        assert.equal(await page.getByText("Review request").count(), 0);
        await page.getByText("Start a new example").click();
        await ask("Plan my day");
        assert.equal(
          await page.getByText("Banana oats", { exact: true }).count(),
          0,
        );
        await page.getByRole("checkbox", { name: /adult without/ }).check();
        await page.getByText("Banana oats", { exact: true }).waitFor();
        if (process.env.CARE_FASTAPI) {
          await ask("I have a cough and headache");
          await page
            .getByRole("log")
            .locator(".rounded-tl-sm")
            .last()
            .waitFor();
          await page.getByText(/Edit symptoms \([1-9]/).waitFor();
        }
        await ask("I want to see a doctor");
        const card = page.getByRole("region", { name: "Appointment request" });
        await card.locator("select").first().selectOption(doc.id);
        await card.locator('label:has(input[name="startsAt"])').first().click();
        await card
          .locator('select[name="reportId"]')
          .selectOption({ index: 1 });
        const consent = card.locator('input[name="consent"]');
        await card.getByText("Review request").click();
        assert.ok(await consent.evaluate((el) => !el.validity.valid));
        await consent.check();
        await card.getByText("Review request").click();
        await ask("yes");
        const confirm = card.getByRole("button", {
          name: "Confirm request and share report",
        });
        await confirm.waitFor();
        assert.equal(writes, 0);
        assert.ok(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        );
        await confirm.click();
        await card.getByText(/Your visit is pending/).waitFor();
        assert.equal(writes, 1);
        assert.ok(
          (await patient.api("appointments")).appointments.some(
            (v) =>
              v.status === "PENDING" && v.report?.topCondition === "Synthetic",
          ),
        );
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
          .locator("main")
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
          .locator("main")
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
