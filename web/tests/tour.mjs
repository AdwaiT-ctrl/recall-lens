// Capture actual UI states after each assertion. Holds are edited for readability.
import { spawn } from "node:child_process";
import { once } from "node:events";
import assert from "node:assert/strict";
export async function film(browser, url) {
  const tab = await browser.newPage({
    viewport: { width: 1440, height: 1060 },
  });
  await tab.goto(url);
  const ready = async (text) => {
    await tab
      .locator("article")
      .getByText(text, { exact: false })
      .first()
      .waitFor();
    await tab.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map((i) => i.decode()));
    });
  };
  await ready("A1263 appears");
  await tab.evaluate(() => {
    const banner = document.createElement("div");
    banner.id = "caption";
    banner.style.cssText =
      "display:flex;align-items:center;gap:35px;position:fixed;bottom:0;left:0;right:0;height:116px;background:#142e2b;color:white;z-index:999;padding:0 86px;pointer-events:none";
    const indicator = document.createElement("span");
    indicator.style.cssText =
      "position:fixed;pointer-events:none;width:30px;height:30px;border-radius:50%;border:2px solid #bd401d;background:#ef815248;box-shadow:0 0 0 3px #ffffff80;z-index:1000;transform:translate(-50%,-50%)";
    indicator.id = "pointer";
    document.body.append(banner, indicator);
  });
  const video = spawn(
    process.env.FFMPEG || "ffmpeg",
    [
      "-y",
      "-loglevel",
      "error",
      "-f",
      "image2pipe",
      "-framerate",
      "15",
      "-c:v",
      "mjpeg",
      "-i",
      "pipe:0",
      "-pix_fmt",
      "yuv420p",
      "-c:v",
      "libx264",
      "-threads",
      "3",
      "-crf",
      "17",
      "-movflags",
      "+faststart",
      "../docs/recall-lens.mp4",
    ],
    { stdio: ["pipe", "inherit", "inherit"] },
  );
  const done = once(video, "close");
  let frames = 0;
  async function hold(count) {
    const buf = await tab.screenshot({ type: "jpeg", quality: 96 });
    for (let i = 0; i < count; i++) {
      if (!video.stdin.write(buf)) await once(video.stdin, "drain");
      frames++;
    }
  }
  async function caption(n, title, line) {
    await tab.evaluate(
      ([n, t, s]) => {
        const box = document.getElementById("caption");
        const num = document.createElement("b"),
          copy = document.createElement("div"),
          heading = document.createElement("strong"),
          label = document.createElement("span");
        num.style.cssText =
          "font-size:22px;color:#ffb196;letter-spacing:2px;white-space:nowrap";
        num.textContent = "0" + n + " / 06";
        heading.style.cssText = "font-size:30px;display:block;line-height:1.35";
        heading.textContent = t;
        label.style.cssText = "color:#dbebe4;font-size:22px";
        label.textContent = s;
        copy.append(heading, label);
        box.replaceChildren(num, copy);
      },
      [n, title, line],
    );
  }
  let x = 385,
    y = 249;
  async function point(a, b, steps = 13) {
    for (let i = 1; i <= steps; i++) {
      const w = (1 - Math.cos((i / steps) * Math.PI)) / 2;
      await tab.evaluate(
        ([x, y]) => {
          const p = document.getElementById("pointer");
          p.style.left = x + "px";
          p.style.top = y + "px";
        },
        [x + (a - x) * w, y + (b - y) * w],
      );
      await hold(1);
    }
    x = a;
    y = b;
  }
  async function click(name) {
    const btn = tab.getByRole("button", { name, exact: true });
    const r = await btn.boundingBox();
    await point(r.x + r.width * 0.8, r.y + r.height * 0.72);
    await btn.click();
  }
  try {
    await caption(
      1,
      "Would you flag this listing for review?",
      "RecallLens searches 1,878 U.S. recall notices using the product name and model number.",
    );
    await point(384, 249, 1);
    await hold(56);
    await point(1151, 786);
    await caption(
      2,
      "Read the original evidence.",
      "The source mentions A1263. A reviewer still needs to check the serial number.",
    );
    await hold(55);
    await click("A1264");
    await ready("A1264 absent");
    await caption(
      3,
      "Change just one digit.",
      "The product name still looks right. The model number is missing from this notice.",
    );
    await point(1024, 569);
    await hold(52);
    await click("A1366");
    await ready("A1366 appears");
    await caption(
      4,
      "A different code brings up a different notice.",
      "The reranker combines keyword matches, embedding similarity and identifier coverage.",
    );
    await hold(60);
    await click("Sample photo");
    await ready("Visual lead only");
    await caption(
      5,
      "Start with an alternate product photo.",
      "MobileNetV3 runs in the browser. A visual match gives the reviewer a lead to verify.",
    );
    await point(755, 563);
    await hold(54);
    await click("Model report");
    await tab.getByText("How reliable is the search?").waitFor();
    await caption(
      6,
      "What if you only have time to check 50 results?",
      "Learned priority catches 26 of 33 ranking mistakes. Reviewing the closest scores catches 19.",
    );
    await point(880, 744);
    await hold(75);
  } finally {
    video.stdin.end();
    await tab.close();
  }
  const [code] = await done;
  assert.equal(code, 0);
  console.log("Video seconds", frames / 15);
}
