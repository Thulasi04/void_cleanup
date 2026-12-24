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
  await page.getByText("Confirm & remove").click();
  await page.getByText("Confirmed", { exact: true }).waitFor();
  const method = page
    .locator("article")
    .filter({ hasText: "CLEANUP RESULT" })
    .getByText(/^(SAM 2.1 \+ LaMa|FGT Video Inpainting)/);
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
