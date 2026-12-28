import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { inflateSync } from "node:zlib";
import { PDFName, PDFDocument } from "pdf-lib";

export default async function check({
  base,
  doc,
  patient,
  admin,
  outside,
  db,
  id,
}) {
  const path = "consult?visit=" + id,
    video = "video?visit=" + id;
  await outside.api(path, undefined, 404);
  await admin.api(path, undefined, 403);
  await patient.api(video, undefined, 409);
  await patient.api(video, { action: "start", sdp: "v=0" }, 403);
  const note = { action: "note", version: 0, text: "Private test revision" };
  await patient.api(path, note, 403);
  await doc.api(path, note, 201);
  await doc.api(path, note, 409);
  await doc.api(path, { ...note, version: 1, text: "Second revision" }, 201);
  assert.equal((await doc.api(path + "&version=1")).note.text, note.text);
  assert.equal((await doc.api(path)).note.version, 2);
  assert.equal("note" in (await patient.api(path)), false);
  const rx = {
    action: "approve",
    approved: true,
    diagnosis: "Synthetic example",
    medications: [
      {
        name: "Test item",
        dose: "Demo",
        frequency: "Example",
        duration: "Demo",
      },
    ],
    instructions: "Synthetic record only",
    followUp: "",
  };
  await patient.api(path, rx, 403);
  await doc.api(path, rx, 409);
  await db.appointment.update({
    where: { id },
    data: { startsAt: new Date(Date.now() - 60000) },
  });
  await outside.api(video, undefined, 404);
  await doc.api(path, { ...rx, approved: false }, 400);
  await doc.api(path, rx, 201);
  await doc.api(path, rx, 409);
  await patient.api("appointments", { action: "cancel", id }, 409);
  const { prescription } = await patient.api(path);
  const check = await fetch(base + "/api/verify-prescription", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ code: prescription.code }),
  });
  const publicRecord = await check.json();
  assert.deepEqual(Object.keys(publicRecord).sort(), [
    "algorithm", "approvedAt", "contentHash", "doctor", "expectedHashMatch",
    "expiresAt", "issuedAt", "medicationCount", "patientMasked", "reason",
    "reference", "revokedAt", "serial", "signatureMatch", "status",
  ]);
  assert.equal(publicRecord.status, "VERIFIED");
  assert.equal(publicRecord.medicationCount, 1);
  assert.ok(publicRecord.patientMasked);
  for (const privateText of ["PATIENT Test", rx.diagnosis, rx.instructions, rx.medications[0].name, note.text]) {
    assert.ok(!JSON.stringify(publicRecord).includes(privateText));
  }
  for (const endpoint of [path, video + "&connected=1", "notices"]) {
    const timing = [];
    for (let i = 0; i < 41; i++) {
      const start = performance.now();
      await patient.api(endpoint);
      if (i) timing.push(performance.now() - start);
    }
    timing.sort((a, b) => a - b);
    console.log(
      endpoint.split("?")[0],
      "median",
      timing[19].toFixed(1),
      "p95",
      timing[37].toFixed(1),
      "ms",
    );
  }
  const times = [];
  await Promise.all(
    Array.from({ length: 8 }, async () => {
      for (let i = 0; i < 10; i++) {
        const t = performance.now();
        await patient.api(path);
        times.push(performance.now() - t);
      }
    }),
  );
  times.sort((a, b) => a - b);
  console.log(
    "consult 8 concurrent, median",
    times[39].toFixed(1),
    "p95",
    times[75].toFixed(1),
    "ms",
  );
  if (!process.env.CARE_BROWSER) return;
  const { chromium } = createRequire(import.meta.url)("playwright-core");
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: [
      "--use-fake-device-for-media-stream",
      "--use-fake-ui-for-media-stream",
    ],
  });
  const pages = [];
  try {
    for (const actor of [patient, doc]) {
      const page = await browser.newPage({
        viewport: { width: 1360, height: 960 },
        acceptDownloads: true,
      });
      pages.push(page);
      page.setDefaultTimeout(12000);
      page.on("pageerror", (e) => console.log(e.message.slice(0, 150)));
      const [name, value] = actor.cookie.split("=");
      await page.context().addCookies([{ name, value, url: base }]);
      await page.goto(base + "/dashboard");
      await page.waitForTimeout(700);
      await page
        .getByText("Appointments", { exact: true })
        .filter({ visible: true })
        .first()
        .click();
      await page
        .getByRole("button", { name: "Consultation", exact: true })
        .first()
        .click();
      await page.getByText("Preview camera").click();
      await page
        .getByText(actor === doc ? "Start call" : "Join call", { exact: true })
        .click();
    }
    for (const page of pages) {
      await page
        .getByText("Connected", { exact: true })
        .waitFor({ timeout: 22000 });
      await page.waitForFunction(
        () => document.querySelector("dialog video")?.videoWidth > 0,
      );
      await page.getByText("Mute", { exact: true }).click();
      await page.getByText("Unmute", { exact: true }).click();
    }
    await pages[1].getByText("Share screen", { exact: true }).click();
    await pages[1].getByText("Stop sharing", { exact: true }).click();
    if (process.env.CARE_SCREENSHOTS)
      await pages[1].screenshot({
        path: process.env.CARE_SCREENSHOTS + "/consultation.png",
      });
    const [download] = await Promise.all([
      pages[0].waitForEvent("download"),
      pages[0].getByText("PDF with QR").click(),
    ]);
    const bytes = await (await download.createReadStream()).toArray();
    const pdf = await PDFDocument.load(Buffer.concat(bytes));
    assert.ok(pdf.getPageCount() > 0);
    const jsQR = createRequire(import.meta.url)("jsqr");
    const img = pdf.context
      .enumerateIndirectObjects()
      .map(([, object]) => object)
      .find(
        (obj) => obj.dict?.get(PDFName.of("Subtype"))?.toString() === "/Image",
      );
    const rgb = inflateSync(img.getContents()),
      rgba = new Uint8ClampedArray(1240 * 1754 * 4);
    for (let i = 0; i < 1240 * 1754; i++) {
      rgba.set(rgb.subarray(i * 3, i * 3 + 3), i * 4);
      rgba[i * 4 + 3] = 255;
    }
    const qr = jsQR(rgba, 1240, 1754);
    assert.ok(
      qr?.data === base + "/verify-prescription#" + prescription.code,
      "QR reference mismatch",
    );
    const lookup = await browser.newPage();
    await lookup.goto(qr.data);
    await lookup.getByText(/Signature Verified/).waitFor();
    await lookup.close();
    console.log("PASS — PDF QR scan and anonymous verification");
    pages[1].once("dialog", (dialog) => dialog.accept());
    await pages[1].getByText("End call").click();
    await pages[0].getByText("Call ended.", { exact: true }).waitFor();
    assert.equal(
      await db.videoVisit.count({
        where: {
          visitId: id,
          offer: null,
          answer: null,
          endedAt: { not: null },
        },
      }),
      1,
    );
    console.log("PASS — two-party video, mute, end, signaling cleanup, PDF");
  } catch (err) {
    for (const page of pages)
      console.log(
        (
          await page
            .locator("dialog[open]")
            .innerText({ timeout: 500 })
            .catch(() => "")
        ).slice(0, 190),
      );
    throw err;
  } finally {
    await browser.close();
  }
}
