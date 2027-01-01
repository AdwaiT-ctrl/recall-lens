// End-to-end regression and optional capture of the production static export.
import assert from "node:assert/strict";
import { chromium } from "playwright";
import { readFile, mkdir } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, resolve, join } from "node:path";
const root = resolve("out");
const dir = resolve("../state/demo");
await mkdir(dir, { recursive: true });
const serve = createServer(async (req, res) => {
  try {
    const pathname = new URL(req.url, "http://localhost").pathname;
    if (!pathname.startsWith("/recall-lens/")) throw Error();
    const f = resolve(root, pathname.slice(13) || "index.html");
    if (!f.startsWith(root + "/")) throw Error();
    const data = await readFile(f);
    res.writeHead(200, {
      "content-type":
        {
          ".wasm": "application/wasm",
          ".js": "text/javascript",
          ".mjs": "text/javascript",
          ".css": "text/css",
          ".json": "application/json",
          ".png": "image/png",
          ".jpeg": "image/jpeg",
          ".woff2": "font/woff2",
          ".html": "text/html",
          ".svg": "image/svg+xml",
        }[extname(f)] ?? "application/octet-stream",
    });
    res.end(data);
  } catch {
    res.writeHead(404);
    res.end();
  }
});
await new Promise((r) => serve.listen(0, "127.0.0.1", r));
const origin =
  process.env.LIVE_ORIGIN || "http://127.0.0.1:" + serve.address().port;
const browser = await chromium.launch({
  channel: process.env.BROWSER || "chrome",
  headless: true,
});
try {
  if (process.env.TOUR)
    await (await import("./tour.mjs")).film(browser, origin + "/recall-lens/");
  const tab = await browser.newPage({
    viewport: { width: 1440, height: 960 },
    acceptDownloads: true,
  });
  const errors = [],
    remote = [];
  tab.on("pageerror", (e) => errors.push(e.message));
  tab.on("request", (r) => {
    if (
      !r.url().startsWith(origin) &&
      !r.url().startsWith("blob:") &&
      !r.url().startsWith("data:")
    )
      remote.push(r.url());
  });
  tab.on("console", (m) => {
    if (m.type() === "error") console.error(m.text().slice(0, 200));
  });
  tab.on("response", (r) => {
    if (r.status() >= 400) console.error(r.status(), r.url().slice(0, 140));
  });
  tab.setDefaultTimeout(90000);
  await tab.goto(origin + "/recall-lens/");
  const snap = async (name) => {
    await tab.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map((i) => i.decode()));
    });
    await tab.screenshot({ path: join(dir, name + ".png") });
  };
  const check = async (text) =>
    tab.locator("article").getByText(text, { exact: false }).first().waitFor();
  await check("A1263 appears");
  await snap("01-home");
  await tab.getByText("Why this result?").click();
  await tab.locator(".why p").first().waitFor();
  await tab.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await snap("02-why");
  await tab.evaluate(() => window.scrollTo(0, 0));
  await tab.getByRole("button", { name: "A1366", exact: true }).click();
  await check("A1366 appears");
  await snap("03-switch");
  await tab.getByRole("button", { name: "A1264", exact: true }).click();
  await check("A1264 absent");
  await snap("04-miss");
  const input = tab.getByLabel("Product or model");
  await input.fill("Anker 535 A1366");
  await input.press("Enter");
  await check("A1366 appears");
  assert.match(await tab.locator("article h2").innerText(), /Anker 535/);
  await snap("05-custom");
  const select = tab.getByLabel("Ranking method");
  for (const m of ["keyword", "dense", "hybrid"]) await select.selectOption(m);
  const dl = tab.waitForEvent("download");
  await tab.getByText("Export review").click();
  const file = await dl;
  const data = JSON.parse(await readFile(await file.path(), "utf8"));
  assert.equal(data.notice, "23147");
  assert.equal(data.query, "Anker 535 A1366");
  await tab.getByRole("button", { name: "Sample photo" }).click();
  await check("Visual lead only");
  assert.match(await tab.locator("article h2").innerText(), /Foodi/);
  await snap("06-photo");
  await tab.getByRole("button", { name: "A1263", exact: true }).click();
  await check("A1263 appears");
  await tab.getByLabel("Product photo").setInputFiles("out/photos/25247.png");
  await check("Visual lead only");
  assert.match(await tab.locator("article h2").innerText(), /Foodi/);
  await tab.getByRole("button", { name: "Model report" }).click();
  await tab.getByText("How reliable is the search?").waitFor();
  await snap("07-report");
  const budget = tab.getByLabel("Review budget", { exact: true }).first();
  const caught = tab.locator(".track strong").first();
  assert.equal(await caught.innerText(), "26 / 33");
  await budget.press("End");
  assert.equal(await caught.innerText(), "33 / 33");
  await tab.setViewportSize({ width: 390, height: 844 });
  assert.ok(
    await tab.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await tab.setViewportSize({ width: 1440, height: 960 });
  await tab.getByRole("button", { name: "Back to review" }).click();
  await tab.getByRole("button", { name: "A1263", exact: true }).click();
  await check("A1263 appears");
  await tab.setViewportSize({ width: 390, height: 844 });
  await snap("08-mobile");
  assert.ok(
    await tab.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  assert.deepEqual(errors, []);
  assert.deepEqual(remote, []);
  console.log(
    "OK: text, identifier mismatch, image, ranking modes, evidence export, report, mobile, no remote requests",
  );
} finally {
  await browser.close();
  serve.close();
}
