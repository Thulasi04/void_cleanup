import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
const path = mkdtempSync(tmpdir() + "/void-") + "/clip.mp4";
execFileSync("ffmpeg", [
  "-loglevel",
  "error",
  "-f",
  "lavfi",
  "-i",
  "color=white:s=320x180:r=24:d=0.21",
  "-vf",
  "drawbox=x=100:y=40:w=120:h=100:color=red:t=fill",
  path,
]);
const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on("pageerror", console.error);
try {
  await page.goto(process.env.STUDIO_URL || "http://127.0.0.1:8001");
  const local = page.getByLabel("Remove selection after tracking");
  await page.waitForSelector("select");
  await page.locator("input[type=file][accept*='mp4']").setInputFiles(path);
  await page.waitForFunction(
    () => document.querySelector("video")?.readyState >= 2,
  );
  if (
    !(await local.isChecked()) ||
    (await page.locator("select").inputValue()) !== "auto"
  )
    throw Error("Unexpected cleanup defaults");
  await page.getByRole("button", { name: "Brush", exact: true }).click();
  await page.locator(".size-control input").fill("72");
  await page.locator("canvas").hover();
  const ring = await page.locator(".brush-ring").boundingBox();
  const canvas = await page.locator("canvas").boundingBox();
  if (!ring || Math.abs(ring.width - (canvas.width * 72) / 320) > 1)
    throw Error("Brush preview size");
  await page.getByRole("button", { name: "Include", exact: true }).click();
  await page.locator("canvas").click();
  await page.getByText("1 frames").waitFor();
  if (process.env.DIFF_MAC) {
    await page.getByLabel("Pipeline").selectOption("diffueraser");
    const resolution = page.getByLabel("Resolution", { exact: true });
    if ((await resolution.inputValue()) !== "640x360")
      throw Error("Default resolution");
    await resolution.selectOption("1280x720");
    await page.getByText(/May exceed 32 GB/).waitFor();
    await resolution.selectOption("960x540");
    await page.getByText(/Pass the 640/).waitFor();
    await resolution.selectOption("custom");
    await page.getByLabel("Width", { exact: true }).fill("784");
    await page.getByLabel("Height", { exact: true }).fill("436");
    await page.getByText(/Target 784 × 436/).waitFor();
    await page.getByText("Test Resolution", { exact: true }).click();
    await page.getByRole("alert").filter({ hasText: "Confirm Mask" }).waitFor();
    await resolution.selectOption("640x360");
    await page.getByText("Track Mask", { exact: true }).click();
    await page
      .getByText("Tracked", { exact: true })
      .waitFor({ timeout: 120000 });
    await page.getByRole("button", { name: "Confirm Mask" }).click();
    await page.getByText(/SAM 2.1 · Mask confirmed/).waitFor();
    await page.getByText("Test Resolution", { exact: true }).click();
    await page
      .getByRole("alert")
      .filter({ hasText: "GPU testing requires the NVIDIA office machine." })
      .waitFor();
    if (await page.getByText("Run DiffuEraser").isEnabled())
      throw Error("GPU render enabled on Mac");
    console.log("Mac DiffuEraser controls and GPU rejection passed");
    const engine = page.getByLabel("Pipeline");
    await engine.selectOption("propainter");
    await page.getByText("Run ProPainter", { exact: true }).waitFor();
    await engine.selectOption("void");
    await page.getByText("Run Netflix VOID", { exact: true }).waitFor();
    await engine.selectOption("vace_local");
    const prompt = page.getByLabel("Object removal prompt");
    if (!(await prompt.inputValue()).startsWith("Remove the masked object"))
      throw Error("VACE default prompt");
    await prompt.fill("Reconstruct the road");
    if ((await resolution.inputValue()) !== "832x480")
      throw Error("VACE default resolution");
    await resolution.selectOption("aspect");
    await resolution.selectOption("custom");
    await page
      .getByLabel("Custom resolution", { exact: true })
      .selectOption("480x832");
    await page.getByText(/Canvas 480 × 832/).waitFor();
    await page.getByRole("button", { name: "Confirm Mask" }).click();
    await page.getByText(/SAM 2.1 · Mask confirmed/).waitFor();
    await page.getByText("Test VACE", { exact: true }).click();
    await page
      .getByRole("alert")
      .filter({ hasText: "NVIDIA office GPU" })
      .waitFor();
    if (await page.getByText("Run VACE", { exact: true }).isEnabled())
      throw Error("VACE enabled on Mac");
    console.log("Mac VACE controls and GPU rejection passed");
    await page.getByLabel("Pipeline").selectOption("auto");
  }
  await page.getByRole("button", { name: "Generate Quadmask" }).click();
  const downloadLink = page.getByRole("link", {
    name: "Download Quadmask MP4",
  });
  await downloadLink.waitFor({ timeout: 120000 });
  const [quadDownload] = await Promise.all([
    page.waitForEvent("download"),
    downloadLink.click(),
  ]);
  if (
    quadDownload.suggestedFilename() !== "quadmask_0.mp4" ||
    (await quadDownload.failure())
  )
    throw Error("Quadmask download failed");
  if (process.env.QUAD_ONLY) {
    console.log("Quadmask download passed");
    await browser.close();
    process.exit(0);
  }
  await page.getByText("Confirm & remove").click();
  await page.getByText("Confirmed", { exact: true }).waitFor();
  const method = page
    .locator("article")
    .filter({ hasText: "CLEANUP RESULT" })
    .getByText(/^(SAM 2.1 \+ LaMa)/);
  await method.waitFor({ timeout: 180000 });
  console.log(await method.textContent());
  await page.getByRole("button", { name: "Compare", exact: true }).click();
  const wipe = page.locator(".wipe");
  const box = await wipe.boundingBox();
  if ((await wipe.getAttribute("aria-valuenow")) !== "50")
    throw Error("Divider not centered");
  const dragTo = (x) =>
    page.mouse.move(box.x + box.width * x, box.y + box.height / 2);
  await dragTo(0.5);
  await page.mouse.down();
  for (const x of [0.15, 0.85]) {
    await dragTo(x);
    await page.waitForFunction(
      (value) =>
        document.querySelector(".wipe").getAttribute("aria-valuenow") === value,
      String(x * 100),
      { timeout: 3000 },
    );
    const clip = await page
      .locator("video")
      .last()
      .evaluate((v) => v.style.clipPath);
    if (
      !clip.includes("%") ||
      Math.abs(parseFloat(clip.split(" ").pop()) - x * 100) > 1
    )
      throw Error("Unexpected wipe " + clip);
  }
  await page.mouse.up();
  await page.getByText("View black and white mask").click();
  await page.getByText("Show color overlay").waitFor();

  const download = page.waitForEvent("download");
  await page.getByText("Download mask sequence").click();
  if (await (await download).failure()) throw Error("Mask download failed");
  console.log("Passed browser workflow");
} finally {
  console.log(await page.locator("[role=status]").textContent());
  await page.screenshot({ path: path + ".png" });
  console.log(path);
  await browser.close();
}
