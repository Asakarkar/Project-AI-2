import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("project-ai-2-demo-mode", "false");
  });
});

test("live API status, empty dataset state, and local image upload preview", async ({ page }) => {
  await page.goto("/dataset");
  await expect(page.getByText("API connected")).toBeVisible();
  await expect(page.getByText("Could not load this data")).toBeVisible();

  await page.goto("/detection");
  await expect(page.getByText("API connected")).toBeVisible();
  await expect(page.getByLabel("YOLO checkpoint")).toContainText("No local detector found");

  const tinyPng = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l1sAAAAASUVORK5CYII=",
    "base64",
  );
  await page.locator('input[type="file"]').setInputFiles({
    name: "ARTIFICIAL_TEST_FIXTURE.png",
    mimeType: "image/png",
    buffer: tinyPng,
  });
  await expect(page.getByText("ARTIFICIAL_TEST_FIXTURE.png")).toBeVisible();
  await expect(page.getByRole("img", { name: "Selected for detection" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run detection" })).toBeDisabled();
  await expect(page.getByText("Preview only · no model output yet")).toBeVisible();
});
