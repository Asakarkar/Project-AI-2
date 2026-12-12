import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.localStorage.setItem("project-ai-2-demo-mode", "true");
  });
});

test("all research dashboard routes render their page headings", async ({ page }) => {
  const routes = [
    { path: "/overview", label: "Research overview", heading: "Research overview" },
    { path: "/dataset", label: "Dataset explorer", heading: "Dataset explorer" },
    { path: "/generator", label: "Synthetic generator", heading: "Synthetic image generator" },
    { path: "/detection", label: "Wildlife detection", heading: "Wildlife detection" },
    { path: "/training", label: "Model training", heading: "Model training" },
    { path: "/experiments", label: "Research experiments", heading: "Research experiments" },
    { path: "/analytics", label: "Analytics", heading: "Analytics" },
  ];

  await page.goto("/");
  for (const route of routes) {
    await page.getByRole("link", { name: route.label }).click();
    await expect(page).toHaveURL(new RegExp(`${route.path}$`));
    await expect(page.getByRole("heading", { name: route.heading, exact: true })).toBeVisible();
    if (route.path === "/overview") {
      await expect(page.locator(".recharts-wrapper").first()).toBeVisible();
    }
  }
});

test("mobile navigation opens and dashboard stays within the viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/overview");
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("link", { name: "Dataset explorer" }).click();
  await expect(page.getByRole("heading", { name: "Dataset explorer", exact: true })).toBeVisible();

  const dimensions = await page.evaluate(() => ({
    viewport: document.documentElement.clientWidth,
    content: document.documentElement.scrollWidth,
  }));
  expect(dimensions.content).toBeLessThanOrEqual(dimensions.viewport);
});
