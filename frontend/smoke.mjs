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
  await page.goto("http://127.0.0.1:8000");
  await page.locator("input[type=file]").setInputFiles(path);
  await page.waitForFunction(
    () => document.querySelector("video")?.readyState >= 2,
  );
  await page.locator("canvas").click();
  await page.getByText("1 frames").waitFor();
  await page.getByText("Confirm & propagate").click();
  await page.getByText("Confirmed", { exact: true }).waitFor();
  await page.getByText("MASK RESULT").waitFor();
  await page.getByText("View black and white mask").click();
  await page.getByText("Show color overlay").waitFor();
  if (await page.getByText(/Gemini|Prepare quadmask/i).count())
    throw Error("Unexpected controls");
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
