import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("project-ai-2-demo-mode", "true");
  });
});

test("dataset filters and illustrative record details work", async ({ page }) => {
  await page.goto("/dataset");
  await expect(page.getByText("Demonstration data is illustrative only")).toBeVisible();
  await page.getByLabel("Illumination").selectOption("night");
  await expect(page.getByText("2 records")).toBeVisible();

  await page.locator("button.group").first().click();
  const dialog = page.getByRole("dialog", { name: "Dataset image details" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText("Demonstration record only. No scientific annotation is attached.")).toBeVisible();
  await dialog.getByRole("button", { name: "Close image details" }).click();
  await expect(dialog).toBeHidden();
});
