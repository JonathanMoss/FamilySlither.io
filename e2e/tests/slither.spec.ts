import { expect, Page, test } from "@playwright/test";

function attachErrorCollectors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      errors.push(`console.error: ${msg.text()}`);
    }
  });
  return errors;
}

async function joinGame(page: Page, name: string, skinIndex: number): Promise<void> {
  await expect(page.locator("#join-dialog")).toBeVisible();
  await page.fill("#nickname-input", name);
  const swatches = page.locator("#skin-picker .skin-swatch");
  await swatches.nth(skinIndex).click();
  await page.click("#play-button");
  await expect(page.locator("#join-dialog")).toBeHidden();
  await expect(page.locator("#hud")).toBeVisible();
  await expect(page.locator("#leaderboard")).toBeVisible();
  await expect(page.locator("#minimap-canvas")).toBeVisible();
}

test("two browser clients connect, move, boost, update leaderboard, and render ?debug=1 without console errors", async ({
  browser,
}) => {
  const ctxA = await browser.newContext();
  const ctxB = await browser.newContext();
  const pageA = await ctxA.newPage();
  const pageB = await ctxB.newPage();

  const errorsA = attachErrorCollectors(pageA);
  const errorsB = attachErrorCollectors(pageB);

  // Client A uses ?debug=1 overlay; Client B uses normal mode.
  await pageA.goto("/?debug=1");
  await pageB.goto("/");

  await joinGame(pageA, "AliceE2E", 0);
  await joinGame(pageB, "BobE2E", 3);

  // Verify debug overlay badge and hook on Client A.
  await expect(pageA.locator("#hud-debug-badge")).toBeVisible();
  const debugFlagA = await pageA.evaluate(() => window.__slitherDebug?.isDebugEnabled());
  expect(debugFlagA).toBe(true);

  // Wait for snapshots to arrive and verify both players appear in the leaderboard.
  await expect
    .poll(async () => pageA.locator("#leaderboard-list").innerText(), { timeout: 5000 })
    .toContain("AliceE2E");
  await expect
    .poll(async () => pageA.locator("#leaderboard-list").innerText(), { timeout: 5000 })
    .toContain("BobE2E");

  const startTick = await pageA.evaluate(() => window.__slitherDebug?.getTick() ?? 0);

  // Move pointer and boost on both clients.
  await pageA.mouse.move(900, 360);
  await pageA.mouse.down();
  await pageB.mouse.move(380, 360);
  await pageB.keyboard.down("Space");

  await pageA.waitForTimeout(450);

  await pageA.mouse.up();
  await pageB.keyboard.up("Space");

  // Verify live simulation ticks progressed and multiple snakes are synced.
  const endTick = await pageA.evaluate(() => window.__slitherDebug?.getTick() ?? 0);
  expect(endTick).toBeGreaterThan(startTick + 5);

  const snakeCount = await pageB.evaluate(() => window.__slitherDebug?.getSnakeCount() ?? 0);
  expect(snakeCount).toBeGreaterThanOrEqual(3);

  // Verify ping HUD updated and zero console/page errors occurred.
  await expect
    .poll(async () => pageA.locator("#hud-ping").innerText(), { timeout: 3000 })
    .toMatch(/^\d+ ms$/);

  expect(errorsA).toEqual([]);
  expect(errorsB).toEqual([]);

  await ctxA.close();
  await ctxB.close();
});

test("boundary or snake collision eliminates player, shows death summary, and allows clean respawn", async ({
  page,
}) => {
  const errors = attachErrorCollectors(page);
  await page.goto("/?debug=1");
  await joinGame(page, "CrashTester", 5);

  // Aim straight right (+X) and boost continuously until hitting the 600-unit boundary (or a bot).
  await page.mouse.move(1200, 360);
  await page.mouse.down();

  await expect(page.locator("#join-dialog")).toBeVisible({ timeout: 10_000 });
  await page.mouse.up();

  const summary = await page.locator("#death-summary").innerText();
  expect(summary).toMatch(/Final length: \d+/);

  // Click Play again to verify clean respawn.
  await page.click("#play-button");
  await expect(page.locator("#join-dialog")).toBeHidden();
  const isPlayingAgain = await page.evaluate(() => window.__slitherDebug?.isPlaying());
  expect(isPlayingAgain).toBe(true);

  expect(errors).toEqual([]);
});
